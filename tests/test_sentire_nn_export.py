#!/usr/bin/env python3
"""
Tests for Sentire NN export functionality.
"""
import os
import sys
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_checkpoint_loading():
    """Test checkpoint loading."""
    run_dir = '/home/marcello/Documents/interactive_ddsp/runs/bakeoff_ddsp_poc/stageB_v8c_b'
    ckpt_path = os.path.join(run_dir, 'state_final.pth')
    state_dict = torch.load(ckpt_path, map_location='cpu')
    assert 'f0_base' in state_dict
    assert state_dict['f0_base'].shape[0] == 5
    print("✓ Checkpoint loading test passed")
    return True


def test_model_loading():
    """Test model loading from checkpoint."""
    from engine_ddsp.sensor_ddsp import SensorDDSP
    from scripts.export_sentire_nn import load_sensor_ddsp_for_export
    
    run_dir = '/home/marcello/Documents/interactive_ddsp/runs/bakeoff_ddsp_poc/stageB_v8c_b'
    model, _ = load_sensor_ddsp_for_export(run_dir, 'state_final.pth', torch.device('cpu'))
    
    assert model.n_sounds == 5
    assert model.block_size == 480
    assert model.sampling_rate == 48000
    print("✓ Model loading test passed")
    return True


def test_export_wrapper():
    """Test export wrapper inference."""
    from scripts.export_sentire_nn import StreamingSensorDDSPExport, load_sensor_ddsp_for_export
    
    run_dir = '/home/marcello/Documents/interactive_ddsp/runs/bakeoff_ddsp_poc/stageB_v8c_b'
    model, _ = load_sensor_ddsp_for_export(run_dir, 'state_final.pth', torch.device('cpu'))
    export_model = StreamingSensorDDSPExport(model, touch_threshold=0.98)
    export_model.eval()
    
    with torch.no_grad():
        sensor = torch.tensor([0.5])
        sound_id = torch.tensor([0])
        note_hz = torch.tensor([0.0])
        reset = torch.tensor([False])
        output = export_model(sensor, sound_id, note_hz, reset)
        
        assert output.shape == (480,)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
        assert output.abs().max() <= 1.0
    
    print("✓ Export wrapper test passed")
    return True


def test_control_parity():
    """Test that different inputs produce different outputs."""
    from scripts.export_sentire_nn import StreamingSensorDDSPExport, load_sensor_ddsp_for_export
    
    run_dir = '/home/marcello/Documents/interactive_ddsp/runs/bakeoff_ddsp_poc/stageB_v8c_b'
    model, _ = load_sensor_ddsp_for_export(run_dir, 'state_final.pth', torch.device('cpu'))
    export_model = StreamingSensorDDSPExport(model, touch_threshold=0.98)
    export_model.eval()
    
    with torch.no_grad():
        sensor_0 = torch.tensor([0.0])
        sensor_1 = torch.tensor([1.0])
        sound_id = torch.tensor([0])
        note_hz = torch.tensor([0.0])
        reset = torch.tensor([False])
        
        output_0 = export_model(sensor_0, sound_id, note_hz, reset)
        export_model.reset_state()
        output_1 = export_model(sensor_1, sound_id, note_hz, reset)
        
        diff = (output_0 - output_1).abs().mean().item()
        assert diff > 1e-6, f"Outputs too similar: {diff}"
    
    print("✓ Control parity test passed")
    return True


def test_state_persistence():
    """Test that state persists across calls."""
    from scripts.export_sentire_nn import StreamingSensorDDSPExport, load_sensor_ddsp_for_export
    
    run_dir = '/home/marcello/Documents/interactive_ddsp/runs/bakeoff_ddsp_poc/stageB_v8c_b'
    model, _ = load_sensor_ddsp_for_export(run_dir, 'state_final.pth', torch.device('cpu'))
    export_model = StreamingSensorDDSPExport(model, touch_threshold=0.98)
    export_model.eval()
    
    with torch.no_grad():
        sensor = torch.tensor([1.0])
        sound_id = torch.tensor([0])
        note_hz = torch.tensor([0.0])
        reset = torch.tensor([False])
        
        output1 = export_model(sensor, sound_id, note_hz, reset)
        output2 = export_model(sensor, sound_id, note_hz, reset)
        
        diff = (output1 - output2).abs().mean().item()
        assert diff > 1e-6, f"State not persisting: {diff}"
    
    print("✓ State persistence test passed")
    return True


def main():
    """Run all tests."""
    print("Running Sentire NN export tests...\n")
    
    results = []
    
    for name, func in [
        ("Checkpoint loading", test_checkpoint_loading),
        ("Model loading", test_model_loading),
        ("Export wrapper", test_export_wrapper),
        ("Control parity", test_control_parity),
        ("State persistence", test_state_persistence),
    ]:
        try:
            passed = func()
            results.append((name, passed))
        except Exception as e:
            print(f"✗ {name} test failed: {e}")
            results.append((name, False))
    
    print("\n" + "="*60)
    print("Test Results:")
    print("="*60)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name:.<40} {status}")
    print("="*60)
    
    all_passed = all(passed for _, passed in results)
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
