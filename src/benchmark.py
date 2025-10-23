"""
Módulo de lógica de benchmarking GPU/CPU
"""

import time
from typing import Dict, Tuple

import numpy as np

try:
    import cupy as cp

    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None


class GPUBenchmark:
    """Clase principal para ejecutar benchmarks de GPU"""

    def __init__(self):
        self.results: Dict[str, float] = {}
        self.gpu_info: Dict[str, str] = {}
        self.use_gpu = False

    def detect_gpu(self) -> bool:
        if not GPU_AVAILABLE:
            self.gpu_info = {
                "name": "CPU (NumPy)",
                "memory": "N/A",
                "compute": "N/A",
                "backend": "NumPy",
            }
            return False
        try:
            device = cp.cuda.Device(0)
            props = cp.cuda.runtime.getDeviceProperties(0)
            device_name = (
                props["name"].decode()
                if isinstance(props["name"], bytes)
                else props["name"]
            )
            mem_info = device.mem_info
            total_mem = mem_info[1] / (1024**2)
            compute_cap = device.compute_capability
            self.gpu_info = {
                "name": device_name,
                "memory": f"{total_mem:.0f} MB",
                "compute": f"{compute_cap[0]}.{compute_cap[1]}",
                "backend": "CuPy + CUDA",
            }
            self.use_gpu = True
            return True
        except Exception:
            self.gpu_info = {
                "name": "CPU (NumPy)",
                "memory": "N/A",
                "compute": "N/A",
                "backend": "NumPy",
            }
            return False

    def benchmark_matrix_multiplication(
        self, size: int = 2048, iterations: int = 3
    ) -> Tuple[float, float]:
        if self.use_gpu:
            xp = cp
            a = xp.random.randn(size, size, dtype=xp.float32)
            b = xp.random.randn(size, size, dtype=xp.float32)
            _ = xp.dot(a, b)
            xp.cuda.Stream.null.synchronize()
            times = []
            for _ in range(iterations):
                start = time.perf_counter()
                c = xp.dot(a, b)
                xp.cuda.Stream.null.synchronize()
                end = time.perf_counter()
                times.append(end - start)
            avg_time = sum(times) / len(times)
            gflops = (2 * size**3) / (avg_time * 1e9)
            return avg_time, gflops
        else:
            xp = np
            a = xp.random.randn(size, size).astype(np.float32)
            b = xp.random.randn(size, size).astype(np.float32)
            _ = xp.dot(a, b)
            times = []
            for _ in range(iterations):
                start = time.perf_counter()
                c = xp.dot(a, b)
                end = time.perf_counter()
                times.append(end - start)
            avg_time = sum(times) / len(times)
            gflops = (2 * size**3) / (avg_time * 1e9)
            return avg_time, gflops

    def benchmark_vector_operations(self, size: int = 50_000_000) -> float:
        if self.use_gpu:
            xp = cp
            a = xp.random.randn(size).astype(xp.float32)
            b = xp.random.randn(size).astype(xp.float32)
            _ = xp.add(a, b)
            xp.cuda.Stream.null.synchronize()
            start = time.perf_counter()
            c = xp.add(a, b)
            d = xp.multiply(c, 2.5)
            e = xp.sqrt(xp.abs(d))
            f = xp.sin(e)
            xp.cuda.Stream.null.synchronize()
            end = time.perf_counter()
        else:
            xp = np
            a = xp.random.randn(size).astype(np.float32)
            b = xp.random.randn(size).astype(np.float32)
            start = time.perf_counter()
            c = xp.add(a, b)
            d = xp.multiply(c, 2.5)
            e = xp.sqrt(xp.abs(d))
            f = xp.sin(e)
            end = time.perf_counter()
        return end - start

    def benchmark_memory_bandwidth(self, size_mb: int = 1024) -> float:
        size = size_mb * 1024 * 1024 // 4
        if self.use_gpu:
            xp = cp
            data = xp.random.randn(size).astype(xp.float32)
            _ = xp.copy(data)
            xp.cuda.Stream.null.synchronize()
            start = time.perf_counter()
            result1 = xp.copy(data)
            result2 = xp.copy(result1)
            result3 = xp.copy(result2)
            result4 = xp.copy(result3)
            xp.cuda.Stream.null.synchronize()
            end = time.perf_counter()
        else:
            xp = np
            data = xp.random.randn(size).astype(np.float32)
            start = time.perf_counter()
            result1 = xp.copy(data)
            result2 = xp.copy(result1)
            result3 = xp.copy(result2)
            result4 = xp.copy(result3)
            end = time.perf_counter()
        bytes_transferred = size * 4 * 4
        gb_per_sec = (bytes_transferred / (1024**3)) / (end - start)
        return gb_per_sec

    def benchmark_compute_intensive(
        self, size: int = 10_000_000, iterations: int = 100
    ) -> float:
        if self.use_gpu:
            xp = cp
            data = xp.random.randn(size).astype(xp.float32)
            _ = xp.sin(data)
            xp.cuda.Stream.null.synchronize()
            start = time.perf_counter()
            for _ in range(iterations):
                result = xp.sin(data) * xp.cos(data) + xp.tan(data / 10.0)
                result = xp.exp(result / 100.0)
                result = xp.log(xp.abs(result) + 1.0)
            xp.cuda.Stream.null.synchronize()
            end = time.perf_counter()
        else:
            xp = np
            data = xp.random.randn(size).astype(np.float32)
            start = time.perf_counter()
            for _ in range(iterations):
                result = xp.sin(data) * xp.cos(data) + xp.tan(data / 10.0)
                result = xp.exp(result / 100.0)
                result = xp.log(xp.abs(result) + 1.0)
            end = time.perf_counter()
        return end - start

    def benchmark_fft(self, size: int = 2**24) -> float:
        if self.use_gpu:
            xp = cp
            data = xp.random.randn(size).astype(xp.complex64)
            _ = xp.fft.fft(data)
            xp.cuda.Stream.null.synchronize()
            start = time.perf_counter()
            result = xp.fft.fft(data)
            xp.cuda.Stream.null.synchronize()
            end = time.perf_counter()
        else:
            xp = np
            data = xp.random.randn(size).astype(np.complex64)
            start = time.perf_counter()
            result = xp.fft.fft(data)
            end = time.perf_counter()
        return end - start

    def calculate_score(self) -> int:
        if not self.results:
            return 0
        matrix_score = self.results.get("matrix_gflops", 1) * 5
        vector_score = 5000 / (self.results.get("vector_ops", 1) * 100)
        bandwidth_score = self.results.get("memory_bw", 1) * 20
        compute_score = 2000 / (self.results.get("compute", 1))
        fft_score = 500 / (self.results.get("fft", 1))
        total_score = int(
            matrix_score + vector_score + bandwidth_score + compute_score + fft_score
        )
        return total_score

    def run_full_benchmark(self) -> Dict[str, float]:
        mat_time, gflops = self.benchmark_matrix_multiplication(2048)
        self.results["matrix_mult"] = mat_time
        self.results["matrix_gflops"] = gflops
        self.results["vector_ops"] = self.benchmark_vector_operations(50_000_000)
        self.results["memory_bw"] = self.benchmark_memory_bandwidth(1024)
        self.results["compute"] = self.benchmark_compute_intensive(10_000_000, 100)
        self.results["fft"] = self.benchmark_fft(2**24)
        return self.results
