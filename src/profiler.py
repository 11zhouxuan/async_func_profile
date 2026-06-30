"""
Custom line-level profiler for async functions with wall time and CPU time tracking.
Based on teacher's implementation with S3 upload support.
Supports both function objects and string names for flexible profiling.
v10.0: Full threading support with CPU time monitoring per line.
"""
import sys
import time
import inspect
import asyncio
import threading
from collections import defaultdict
from functools import wraps


class AsyncLineProfiler:
    """Line-level profiler for async functions with wall time and CPU time tracking."""
    
    def __init__(self, targets=None):
        """
        Initialize the profiler.
        
        Args:
            targets: List of monitoring targets. Can be:
                    - Function objects (recommended for precise matching)
                    - String names (for fuzzy matching by function name)
                    Example: [func1, func2, "func3", MyClass.method]
                    If None, no functions will be profiled.
        """
        self.target_codes = set()  # Store Code Objects (precise matching)
        self.target_names = set()  # Store string names (fuzzy matching)
        self.target_functions_order = []  # Preserve order for printing
        
        if targets:
            for t in targets:
                if isinstance(t, str):
                    self.target_names.add(t)
                    self.target_functions_order.append(t)
                elif hasattr(t, '__code__'):
                    self.target_codes.add(t.__code__)
                    self.target_functions_order.append(t.__code__.co_name)
        
        # Data storage structures - now tracking both wall time and CPU time
        self.data_wall_stats = defaultdict(lambda: defaultdict(float))
        self.data_cpu_stats = defaultdict(lambda: defaultdict(float))
        self.data_counts = defaultdict(lambda: defaultdict(int))
        self.function_call_counts = defaultdict(int)
        
        # Thread-local storage for multi-threaded profiling
        self._thread_local = threading.local()
        
        # For patching event loop and threading
        self._original_run_in_executor = None
        self._original_thread_run = None
        self._loop = None

    def _get_thread_store(self):
        """Get thread-local storage for tracking state."""
        if not hasattr(self._thread_local, 'initialized'):
            self._thread_local.last_wall = {}
            self._thread_local.last_cpu = {}
            self._thread_local.last_lineno = {}
            self._thread_local.paused_on = {}
            self._thread_local.initialized = True
        return self._thread_local

    def trace_callback(self, frame, event, arg):
        """Trace callback for sys.settrace."""
        # --- 1. Filtering logic ---
        if event == 'call':
            # A. Precise matching (by code object)
            if frame.f_code in self.target_codes:
                self.function_call_counts[frame.f_code] += 1
                return self.trace_callback
            # B. Name matching (by function name string)
            elif frame.f_code.co_name in self.target_names:
                self.target_codes.add(frame.f_code)
                self.function_call_counts[frame.f_code] += 1
                return self.trace_callback
            return None

        # --- 2. Core analysis logic ---
        store = self._get_thread_store()
        code = frame.f_code
        now_wall = time.perf_counter()
        now_cpu = time.thread_time()
        
        # Calculate time delta for both wall time and CPU time
        if frame in store.last_wall:
            delta_wall = now_wall - store.last_wall[frame]
            delta_cpu = now_cpu - store.last_cpu[frame]
            prev_line = store.last_lineno.get(frame)
            if prev_line:
                self.data_wall_stats[code][prev_line] += delta_wall
                self.data_cpu_stats[code][prev_line] += delta_cpu

        store.last_wall[frame] = now_wall
        store.last_cpu[frame] = now_cpu

        # Handle Hits (merge await suspension)
        if event == 'line':
            current_line = frame.f_lineno
            # If resuming from suspended state, don't increment Hit, only add time
            if store.paused_on.get(frame) == current_line:
                del store.paused_on[frame]
            else:
                self.data_counts[code][current_line] += 1
            
            store.last_lineno[frame] = current_line
            if frame in store.paused_on:
                del store.paused_on[frame]

        elif event == 'return':
            store.last_lineno[frame] = frame.f_lineno
            store.paused_on[frame] = frame.f_lineno

        return self.trace_callback

    def _wrap_for_thread(self, func):
        """Wrap function to enable tracing in thread pool."""
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Enable tracing in the thread
            sys.settrace(self.trace_callback)
            try:
                return func(*args, **kwargs)
            finally:
                sys.settrace(None)
        return wrapper

    def _patch_event_loop(self):
        """Patch loop.run_in_executor to auto-trace thread pool functions."""
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # No event loop, skip patching

        # Save original method
        self._original_run_in_executor = self._loop.run_in_executor

        # Define patched method
        def patched_run_in_executor(executor, func, *args):
            # Auto-wrap the function to enable tracing
            wrapped_func = self._wrap_for_thread(func)
            # Call original method with wrapped function
            return self._original_run_in_executor(executor, wrapped_func, *args)

        # Replace the method on the loop instance
        self._loop.run_in_executor = patched_run_in_executor

    def _unpatch_event_loop(self):
        """Restore original loop.run_in_executor."""
        if self._loop and self._original_run_in_executor:
            self._loop.run_in_executor = self._original_run_in_executor

    def _patch_threading(self):
        """
        Patch threading.Thread.run to auto-trace all threads.
        This enables automatic tracing for all threads created via threading.Thread().start()
        """
        self._original_thread_run = threading.Thread.run

        def patched_thread_run(thread_self):
            # thread_self is the specific Thread instance
            # Enable tracing before executing the thread's run logic
            sys.settrace(self.trace_callback)
            try:
                self._original_thread_run(thread_self)
            finally:
                sys.settrace(None)
        
        threading.Thread.run = patched_thread_run

    def _unpatch_threading(self):
        """Restore original threading.Thread.run."""
        if self._original_thread_run:
            threading.Thread.run = self._original_thread_run

    def start(self):
        """Start profiling."""
        sys.settrace(self.trace_callback)
        self._patch_event_loop()  # Auto-patch asyncio
        self._patch_threading()   # Auto-patch threading

    def stop(self):
        """Stop profiling."""
        sys.settrace(None)
        self._unpatch_event_loop()
        self._unpatch_threading()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        self.print_stats()

    def print_stats(self, logger=None, return_text=False):
        """
        Print profiling statistics for all profiled functions.
        
        Args:
            logger: Logger instance to print to. If None, prints to stdout.
            return_text: If True, returns the statistics text instead of printing.
            
        Returns:
            str or None: Statistics text if return_text=True, otherwise None.
        """
        if not self.data_wall_stats:
            return "" if return_text else None

        output_lines = []
        output_lines.append("\n" + "=" * 100)
        output_lines.append("[CUSTOM LINE PROFILER v10.0] Profiling Results (Wall Time + CPU Time)")
        output_lines.append("=" * 100)

        # Build a mapping from function name to code object
        func_name_to_code = {}
        for code in self.data_wall_stats.keys():
            func_name_to_code[code.co_name] = code

        # Print functions in the order they were declared in targets
        # Only print functions that have stats
        functions_to_print = [f for f in self.target_functions_order if f in func_name_to_code]
        
        for func_name in functions_to_print:
            code = func_name_to_code[func_name]
            lines_wall = self.data_wall_stats[code]
            lines_cpu = self.data_cpu_stats[code]
            filename = code.co_filename
            
            # Use inspect to get precise function source code range
            try:
                source_lines, start_line = inspect.getsourcelines(code)
            except OSError:
                output_lines.append(f"\nCould not find source code for {func_name}")
                continue

            # Summary statistics
            total_wall = sum(lines_wall.values())
            total_cpu = sum(lines_cpu.values())
            total_calls = self.function_call_counts[code]
            avg_wall_time = total_wall / total_calls if total_calls > 0 else 0
            avg_cpu_time = total_cpu / total_calls if total_calls > 0 else 0
            
            output_lines.append(f"\nFunction: {func_name}")
            output_lines.append(f"File: {filename}:{start_line}")
            output_lines.append(f"Total Calls: {total_calls}")
            output_lines.append(f"Total Wall Time: {total_wall:.4f}s | Total CPU Time: {total_cpu:.4f}s")
            output_lines.append(f"Avg Wall Time/Call: {avg_wall_time:.4f}s | Avg CPU Time/Call: {avg_cpu_time:.4f}s")
            output_lines.append("-" * 100)
            output_lines.append(f"{'Line':<8} {'Hits':<10} {'Wall(s)':<15} {'CPU(s)':<15} {'% Wall':<10} {'Code'}")
            output_lines.append("-" * 100)
            
            hit_data = self.data_counts[code]
            
            # Iterate through the function's actual source code lines
            for i, line in enumerate(source_lines):
                # Calculate current absolute line number
                current_lineno = start_line + i
                
                t_wall = lines_wall.get(current_lineno)
                t_cpu = lines_cpu.get(current_lineno)
                hits = hit_data.get(current_lineno, 0)
                
                # Filter out completely unexecuted and empty lines for cleaner output
                if hits == 0 and not t_wall and not line.strip():
                    continue
                
                hits_str = str(hits) if hits > 0 else ""
                wall_str = f"{t_wall:.4f}" if t_wall is not None else ""
                cpu_str = f"{t_cpu:.4f}" if t_cpu is not None else ""
                
                percent = 0.0
                if t_wall and total_wall > 0:
                    percent = (t_wall / total_wall) * 100
                percent_str = f"{percent:.1f}%" if percent > 0 else ""
                
                marker = " *" if percent > 10 else " "
                
                # rstrip to prevent extra newlines
                output_lines.append(
                    f"{current_lineno:<8} {hits_str:<10} {wall_str:<15} {cpu_str:<15} {percent_str:<10}{marker} {line.rstrip()}"
                )
            output_lines.append("-" * 100)
        
        output_lines.append("=" * 100 + "\n")
        
        # Generate output text
        output_text = "\n".join(output_lines)
        
        # If return_text is True, return the text without printing
        if return_text:
            return output_text
        
        # Otherwise, print to logger or stdout
        if logger:
            logger.info(output_text)
        else:
            print(output_text)