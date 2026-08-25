"""
Project Apeiron - High-Performance ONNX Model Exporter & Validator
Compiles trained PyTorch Reinforcement Learning Actor Policy into standard .onnx
and runs numerical parity and microsecond latency benchmarks with ONNXRuntime.
"""

import os
import time
import torch
import numpy as np
from typing import Dict, Any, Optional

import onnx
import onnxruntime as ort

from src.rl.policy_network import ApeironActorDeployable


class ApeironONNXExporter:
    """
    Exports Apeiron Reinforcement Learning Policy Network into production .onnx:
    - Input Tensor: 'state_input' (shape: [batch_size, 12])
    - Output Tensor: 'action_output' (shape: [batch_size, 1])
    - Compatible with MetaTrader 5, DirectML, CUDA, and C++ inference runtimes.
    """
    def __init__(self, output_dir: Optional[str] = None):
        if output_dir is None:
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            self.output_dir = os.path.join(project_root, "models")
        else:
            self.output_dir = os.path.abspath(output_dir)
            
        os.makedirs(self.output_dir, exist_ok=True)

    def export_actor_to_onnx(
        self,
        actor_model: ApeironActorDeployable,
        model_name: str = "apeiron_rl_policy.onnx"
    ) -> Dict[str, Any]:
        """
        Compiles and validates PyTorch actor model into .onnx file.
        """
        actor_model.eval()
        export_path = os.path.join(self.output_dir, model_name)
        
        # 1. Dummy Input Vector (Batch size 1, 12 state features)
        dummy_input = torch.randn(1, 12, dtype=torch.float32)
        
        # 2. Export to ONNX via standard TorchScript backend
        try:
            torch.onnx.export(
                actor_model,
                dummy_input,
                export_path,
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=["state_input"],
                output_names=["action_output"],
                dynamic_axes={
                    "state_input": {0: "batch_size"},
                    "action_output": {0: "batch_size"}
                },
                dynamo=False
            )
        except TypeError:
            torch.onnx.export(
                actor_model,
                dummy_input,
                export_path,
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=["state_input"],
                output_names=["action_output"],
                dynamic_axes={
                    "state_input": {0: "batch_size"},
                    "action_output": {0: "batch_size"}
                }
            )
        
        # 3. ONNX Schema Verification
        onnx_model = onnx.load(export_path)
        onnx.checker.check_model(onnx_model)
        
        # 4. Numerical Parity Verification (PyTorch vs ONNXRuntime)
        test_states = np.random.randn(10, 12).astype(np.float32)
        with torch.no_grad():
            torch_out = actor_model(torch.tensor(test_states)).numpy()
            
        ort_session = ort.InferenceSession(export_path, providers=["CPUExecutionProvider"])
        ort_inputs = {"state_input": test_states}
        ort_out = ort_session.run(None, ort_inputs)[0]
        
        max_diff = float(np.max(np.abs(torch_out - ort_out)))
        is_parity_valid = max_diff < 1e-4
        
        # 5. Latency Benchmark (1,000 forward passes)
        single_input = {"state_input": test_states[0:1]}
        # Warmup
        for _ in range(50):
            _ = ort_session.run(None, single_input)
            
        t0 = time.perf_counter()
        n_iters = 1000
        for _ in range(n_iters):
            _ = ort_session.run(None, single_input)
        t1 = time.perf_counter()
        
        avg_latency_ms = ((t1 - t0) / n_iters) * 1000.0
        avg_latency_us = avg_latency_ms * 1000.0
        file_size_kb = os.path.getsize(export_path) / 1024.0
        
        return {
            "success": True,
            "export_path": export_path,
            "file_size_kb": round(file_size_kb, 2),
            "max_numerical_diff": max_diff,
            "is_parity_valid": is_parity_valid,
            "avg_latency_ms": round(avg_latency_ms, 4),
            "avg_latency_us": round(avg_latency_us, 2),
            "input_shape": [None, 12],
            "output_shape": [None, 1]
        }
