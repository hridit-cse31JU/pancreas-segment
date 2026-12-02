"""Milestone 1 verification tests for PRAC-2.5D v3.2.6 Stage-2 blocks, configs, and PRAC25DUNet."""

from pathlib import Path
import gc
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.preprocessing import load_config
from models import (
    HaarDWTSkipGate,
    IPDDownsample,
    PRAC25DConfig,
    PRAC25DUNet,
    ResConvBlock,
    SABZC,
    SDFFiLM,
    build_stage2_model_from_config,
)


CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"
STAGE2_VARIANTS = ("m0_hard", "m0_avg", "m0_avgH", "m1", "m2", "m3", "m4")


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class TestPRACBlocks(unittest.TestCase):
    """Unit tests for reusable Stage-2 architectural blocks."""

    def test_resconv_block_shapes_and_residual_projection(self) -> None:
        torch.manual_seed(42)
        same_ch = ResConvBlock(32, 32, groups=8)
        self.assertIsInstance(same_ch.proj, nn.Identity)
        x = torch.randn(2, 32, 24, 24, requires_grad=True)
        y = same_ch(x)
        self.assertEqual(y.shape, (2, 32, 24, 24))
        self.assertTrue(torch.isfinite(y).all().item())
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all().item())

        diff_ch = ResConvBlock(3, 32, groups=8)
        self.assertIsInstance(diff_ch.proj, nn.Sequential)
        x3 = torch.randn(2, 3, 24, 24)
        y32 = diff_ch(x3)
        self.assertEqual(y32.shape, (2, 32, 24, 24))
        self.assertTrue(torch.isfinite(y32).all().item())

    def test_ipd_epoch0_matches_avgpool_exactly_and_learns(self) -> None:
        torch.manual_seed(42)
        ipd = IPDDownsample(32)
        ipd.eval()
        x = torch.randn(2, 32, 48, 48, requires_grad=True)
        out = ipd(x)
        ref = F.avg_pool2d(x, kernel_size=2, stride=2)

        self.assertEqual(out.shape, (2, 32, 24, 24))
        self.assertTrue(torch.allclose(out, ref, atol=1e-6))

        out.pow(2).mean().backward()
        self.assertIsNotNone(ipd.conv.weight.grad)
        self.assertTrue(torch.isfinite(ipd.conv.weight.grad).all().item())
        self.assertGreater(ipd.conv.weight.grad.abs().sum().item(), 0.0)

    def test_haar_dwt_skip_gate_epoch0_identity_and_gradient(self) -> None:
        torch.manual_seed(42)
        for ch in (32, 64, 128):
            gate = HaarDWTSkipGate(ch)
            gate.eval()
            x = torch.randn(2, ch, 48, 48, requires_grad=True)
            out = gate(x)
            self.assertEqual(out.shape, x.shape)
            self.assertTrue(
                torch.allclose(out, x, atol=1e-5),
                msg=f"Epoch-0 Haar identity failed for ch={ch}",
            )
            out.sum().backward()
            self.assertIsNotNone(gate.gate[2].weight.grad)
            self.assertTrue(torch.isfinite(gate.gate[2].weight.grad).all().item())

        # Perturb final gate layer and verify output smoothly diverges from identity
        gate = HaarDWTSkipGate(32)
        with torch.no_grad():
            gate.gate[2].bias.fill_(1.0)
        x = torch.randn(1, 32, 16, 16)
        self.assertFalse(torch.allclose(gate(x), x, atol=1e-4))

    def test_sabzc_shapes_spacing_sensitivity_and_valid_z_masking(self) -> None:
        torch.manual_seed(42)
        for ch, hw in ((192, 24), (256, 12)):
            sabzc = SABZC(channels=ch, num_heads=4, dropout=0.0, num_freqs=8)
            sabzc.eval()
            B, Z = 2, 16
            x = torch.randn(B * Z, ch, hw, hw)
            dz = torch.tensor([[2.5], [3.0]], dtype=torch.float32)
            valid_z = torch.ones(B, Z, dtype=torch.bool)
            valid_z[1, :3] = False
            valid_z[1, -3:] = False

            out = sabzc(x, dz=dz, valid_z=valid_z)
            self.assertEqual(out.shape, (B * Z, ch, hw, hw))
            self.assertTrue(torch.isfinite(out).all().item())

            # Masked slices must be identically zeroed
            out_bz = out.reshape(B, Z, ch, hw, hw)
            self.assertEqual(out_bz[1, :3].abs().max().item(), 0.0)
            self.assertEqual(out_bz[1, -3:].abs().max().item(), 0.0)

            # Changing content in masked slices must NOT leak into valid slices
            x_perturbed = x.clone().reshape(B, Z, ch, hw, hw)
            x_perturbed[1, :3] += 50.0
            x_perturbed[1, -3:] -= 50.0
            out_perturbed = sabzc(
                x_perturbed.reshape(B * Z, ch, hw, hw), dz=dz, valid_z=valid_z
            ).reshape(B, Z, ch, hw, hw)
            self.assertTrue(
                torch.allclose(out_bz[1, 3:-3], out_perturbed[1, 3:-3], atol=1e-5)
            )

            # Changing dz must change output via spacing-aware positional embedding
            out_dz = sabzc(x, dz=torch.tensor([[1.2], [3.0]]), valid_z=valid_z).reshape(
                B, Z, ch, hw, hw
            )
            self.assertFalse(torch.allclose(out_bz[0], out_dz[0], atol=1e-5))

    def test_sdf_film_epoch0_identity_and_gamma_bounds(self) -> None:
        torch.manual_seed(42)
        film = SDFFiLM(feat_channels=32, hidden_channels=16, groups=4)
        film.eval()
        f_dec = torch.randn(2, 32, 24, 24)
        s_hat = torch.tanh(torch.randn(2, 1, 24, 24))
        f_cond = film(f_dec, s_hat)
        self.assertEqual(f_cond.shape, f_dec.shape)
        self.assertTrue(torch.allclose(f_cond, f_dec, atol=1e-6))

        # With moderate weights, gamma stays strictly inside (-2, +2);
        # with saturated weights, float32 tanh saturates within [-2, +2].
        with torch.no_grad():
            film.net[3].weight.fill_(0.25)
            film.net[3].bias.fill_(0.25)
        gb_mod = film.net(s_hat)
        gamma_raw_mod, _ = gb_mod.chunk(2, dim=1)
        gamma_mod = 2.0 * torch.tanh(gamma_raw_mod / 2.0)
        self.assertTrue((gamma_mod > -2.0).all().item())
        self.assertTrue((gamma_mod < 2.0).all().item())

        with torch.no_grad():
            film.net[3].weight.fill_(10.0)
            film.net[3].bias.fill_(10.0)
        gb = film.net(s_hat)
        gamma_raw, _ = gb.chunk(2, dim=1)
        gamma = 2.0 * torch.tanh(gamma_raw / 2.0)
        self.assertTrue((gamma >= -2.0).all().item())
        self.assertTrue((gamma <= 2.0).all().item())


class TestPRACStage2ConfigsAndModel(unittest.TestCase):
    """Verify YAML inheritance, module activation, tensor shapes, and M0_hard-M4 ablation ladder."""

    def test_default_yaml_unchanged_and_experiment_configs_distinct(self) -> None:
        default_cfg = load_config(CONFIGS_DIR / "default.yaml")
        self.assertEqual(default_cfg["model"]["in_channels"], 1)
        self.assertEqual(default_cfg["paths"]["output_dir"], "./outputs/baseline_unet")
        self.assertNotIn("base_config", default_cfg)

        output_dirs = set()
        for name in STAGE2_VARIANTS:
            cfg = load_config(CONFIGS_DIR / f"{name}.yaml")
            self.assertEqual(cfg["experiment_name"], name)
            self.assertEqual(cfg["paths"]["output_dir"], f"./outputs/{name}")
            output_dirs.add(cfg["paths"]["output_dir"])
            self.assertEqual(cfg["training"]["epochs"], 80)
            self.assertEqual(cfg["training"]["grad_accum_steps"], 2)
        self.assertEqual(len(output_dirs), len(STAGE2_VARIANTS))

    def test_module_activation_and_parameter_hierarchy_across_variants(self) -> None:
        expected_specs = {
            "m0_hard": ("MaxPool2d", False, False, "flat_3class", False, 3, "flat_3class"),
            "m0_avg": ("AvgPool2d", False, False, "flat_3class", False, 3, "flat_3class"),
            "m0_avgH": ("AvgPool2d", True, False, "flat_3class", False, 3, "flat_3class"),
            "m1": ("IPDDownsample", True, False, "flat_3class", False, 3, "flat_3class"),
            "m2": ("IPDDownsample", True, True, "flat_3class", False, 3, "flat_3class"),
            "m3": ("IPDDownsample", True, True, "hierarchical_sdf", False, 3, "hierarchical_5term"),
            "m4": ("IPDDownsample", True, True, "hierarchical_sdf", True, 4, "hierarchical_5term"),
        }

        param_counts: dict[str, int] = {}
        for name, (
            down_cls,
            has_haar,
            has_sabzc,
            head_type,
            has_bypass,
            in_ch,
            loss_type,
        ) in expected_specs.items():
            cfg = load_config(CONFIGS_DIR / f"{name}.yaml")
            self.assertEqual(cfg["loss"]["type"], loss_type)
            model = build_stage2_model_from_config(cfg)

            self.assertEqual(model.config.in_channels, in_ch)
            self.assertEqual(type(model.enc1.down).__name__, down_cls)
            self.assertEqual(model.haar_gates is not None, has_haar)
            if has_haar:
                self.assertEqual(len(model.haar_gates), 3)
            self.assertEqual(model.sabzc_l4 is not None, has_sabzc)
            self.assertEqual(model.sabzc_l5 is not None, has_sabzc)
            self.assertEqual(model.config.head_type, head_type)
            self.assertEqual(model.config.use_delta_hu_bypass, has_bypass)

            if head_type == "flat_3class":
                self.assertTrue(hasattr(model, "flat_head"))
                self.assertFalse(hasattr(model, "sdf_film"))
            else:
                self.assertTrue(hasattr(model, "sdf_film"))
                expected_cond_in = 33 if has_bypass else 32
                self.assertEqual(model.cond_head.in_channels, expected_cond_in)

            param_counts[name] = count_trainable_parameters(model)

        # Verify monotonic parameter relationships along the ablation ladder
        self.assertEqual(param_counts["m0_hard"], param_counts["m0_avg"])
        self.assertGreater(param_counts["m0_avgH"], param_counts["m0_avg"])
        # M1 differs from M0_avgH by IPD 1x1 grouped conv weights: 4 * (32 + 64 + 128 + 192) = 1,664
        self.assertEqual(param_counts["m1"] - param_counts["m0_avgH"], 1664)
        self.assertGreater(param_counts["m2"], param_counts["m1"])
        self.assertGreater(param_counts["m3"], param_counts["m2"])
        # M4 differs from M3 by 1 input channel in L1 conv1 (3->4: +32*9=288) + L1 proj (32*1=32) + Cond(32->33: +1) = +321
        self.assertEqual(param_counts["m4"] - param_counts["m3"], 321)

    def test_forward_shapes_all_variants_at_192x192(self) -> None:
        torch.manual_seed(42)
        dz = torch.tensor([[2.5]], dtype=torch.float32)
        valid_z = torch.ones((1, 16), dtype=torch.bool)

        for name in STAGE2_VARIANTS:
            cfg = load_config(CONFIGS_DIR / f"{name}.yaml")
            model = build_stage2_model_from_config(cfg)
            model.eval()
            c_in = cfg["model"]["in_channels"]
            x = torch.randn(1, 16, c_in, 192, 192)
            with torch.no_grad():
                out = model(x, dz=dz, valid_z=valid_z)

            if cfg["model"]["head_type"] == "flat_3class":
                self.assertEqual(set(out.keys()), {"logits"})
                self.assertEqual(out["logits"].shape, (1, 16, 3, 192, 192))
                self.assertTrue(torch.isfinite(out["logits"]).all().item())
            else:
                expected_keys = {
                    "logit_union",
                    "p_union",
                    "S_hat",
                    "logit_cond",
                    "p_cond",
                    "p_tumor",
                    "p_parenchyma",
                    "logit_edge",
                }
                self.assertEqual(set(out.keys()), expected_keys)
                for key, tensor in out.items():
                    self.assertEqual(tensor.shape, (1, 16, 1, 192, 192), msg=key)
                    self.assertTrue(torch.isfinite(tensor).all().item(), msg=key)
                self.assertTrue(
                    torch.allclose(
                        out["p_tumor"] + out["p_parenchyma"], out["p_union"], atol=1e-6
                    )
                )
                self.assertTrue((out["S_hat"] >= -1.0).all().item())
                self.assertTrue((out["S_hat"] <= 1.0).all().item())
            del model, x, out
            gc.collect()

    def test_batch2_m4_training_forward_and_backward(self) -> None:
        """Verify batch=2, Z=16, C=4 M4 forward + backward with valid_z masking."""
        torch.manual_seed(42)
        cfg = load_config(CONFIGS_DIR / "m4.yaml")
        model = build_stage2_model_from_config(cfg)
        model.train()

        # Use 64x64 on CPU so all 5 levels down to 4x4 run within local 8 GB RAM
        x = torch.randn(2, 16, 4, 64, 64)
        dz = torch.tensor([[2.5], [2.0]], dtype=torch.float32)
        valid_z = torch.ones((2, 16), dtype=torch.bool)
        valid_z[1, :2] = False

        out = model(x, dz=dz, valid_z=valid_z)
        loss = (
            out["logit_union"].mean()
            + out["S_hat"].mean()
            + out["logit_cond"].mean()
            + out["logit_edge"].mean()
        )
        loss.backward()
        for p_name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"Missing grad for {p_name}")
            self.assertTrue(
                torch.isfinite(param.grad).all().item(),
                msg=f"Non-finite grad for {p_name}",
            )

    def test_2d_slice_independence_vs_25d_cross_slice_context(self) -> None:
        """M0_hard..M1 keep 16 slices strictly independent; M2..M4 share Z-context."""
        torch.manual_seed(42)
        dz = torch.tensor([[2.5]], dtype=torch.float32)
        valid_z = torch.ones((1, 16), dtype=torch.bool)

        for name in ("m0_hard", "m0_avg", "m0_avgH", "m1"):
            model = build_stage2_model_from_config(load_config(CONFIGS_DIR / f"{name}.yaml"))
            model.eval()
            x1 = torch.randn(1, 16, 3, 48, 48)
            x2 = x1.clone()
            x2[:, 0] += 10.0  # Modify slice 0 only
            with torch.no_grad():
                y1 = model(x1)["logits"]
                y2 = model(x2)["logits"]
            self.assertTrue(
                torch.allclose(y1[:, 5], y2[:, 5], atol=1e-6),
                msg=f"{name} leaked cross-slice context",
            )

        for name in ("m2", "m3", "m4"):
            cfg = load_config(CONFIGS_DIR / f"{name}.yaml")
            model = build_stage2_model_from_config(cfg)
            model.eval()
            c_in = cfg["model"]["in_channels"]
            x1 = torch.randn(1, 16, c_in, 48, 48)
            x2 = x1.clone()
            x2[:, 0] += 10.0
            with torch.no_grad():
                out1 = model(x1, dz=dz, valid_z=valid_z)
                out2 = model(x2, dz=dz, valid_z=valid_z)
            key = "logits" if name == "m2" else "logit_union"
            self.assertFalse(
                torch.allclose(out1[key][:, 1], out2[key][:, 1], atol=1e-6),
                msg=f"{name} failed to share cross-slice Z-context",
            )

    def test_m4_delta_hu_bypass_and_config_validation_errors(self) -> None:
        torch.manual_seed(42)
        model = build_stage2_model_from_config(load_config(CONFIGS_DIR / "m4.yaml"))
        model.eval()
        # Verify Cond(33->1) bypass directly depends on channel 3
        with torch.no_grad():
            model.cond_head.weight.zero_()
            model.cond_head.bias.zero_()
            model.cond_head.weight[0, 32, 0, 0] = 2.0

        x = torch.zeros(1, 16, 4, 48, 48)
        x[:, :, 3] = 0.75
        dz = torch.tensor([[2.5]], dtype=torch.float32)
        valid_z = torch.ones((1, 16), dtype=torch.bool)
        with torch.no_grad():
            out = model(x, dz=dz, valid_z=valid_z)
        self.assertTrue(
            torch.allclose(
                out["logit_cond"], torch.full((1, 16, 1, 48, 48), 1.5), atol=1e-6
            )
        )

        # Invalid configuration checks
        with self.assertRaises(ValueError):
            PRAC25DConfig(in_channels=3, head_type="hierarchical_sdf", use_delta_hu_bypass=True)
        with self.assertRaises(ValueError):
            PRAC25DConfig(in_channels=4, head_type="flat_3class", use_delta_hu_bypass=True)
        with self.assertRaises(ValueError):
            PRAC25DConfig(downsample_type="strided_conv")

        m2 = build_stage2_model_from_config(load_config(CONFIGS_DIR / "m2.yaml"))
        with self.assertRaises(ValueError):
            m2(torch.randn(1, 16, 3, 48, 48))  # Missing dz and valid_z


if __name__ == "__main__":
    unittest.main()
