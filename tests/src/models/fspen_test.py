import pytest
import torch
import torch.nn as nn

from src.models.fspen import FSPEN

BATCH_SIZE = 4
# The model expects input shape (B*T, 2, F)
INPUT_CHANNELS = 2  # Real and Imaginary
FREQ_BINS = 257  # Must be compatible with n_splits (e.g., divisible by 5)
N_SPLITS = 5


# --- Fixtures ---


@pytest.fixture(scope="module")
def model():
    return FSPEN(n_splits=N_SPLITS)


@pytest.fixture(scope="module")
def input_tensor():
    return torch.randn(BATCH_SIZE, INPUT_CHANNELS, FREQ_BINS)


# --- Tests ---


def test_model_initialization(model):
    """Verifies that the model and all its sub-components are initialized correctly."""
    assert isinstance(model.fullband_encoder, nn.Module)
    assert isinstance(model.subband_encoder, nn.Module)
    assert isinstance(model.feature_merge, nn.Module)
    assert isinstance(model.dpe, nn.Module)
    assert isinstance(model.feature_split, nn.Module)
    assert isinstance(model.subband_decoder, nn.Module)
    assert isinstance(model.fullband_decoder, nn.Module)
    assert model.n_splits == N_SPLITS


def test_forward_output_shape(model, input_tensor):
    """Verifies that the forward pass runs and returns a complex tensor of the correct shape."""
    output = model(input_tensor)

    assert torch.is_complex(output), "Output tensor should be complex-valued."

    # Check Output Shape
    assert output.shape[0] == BATCH_SIZE
    assert output.shape[-1] == FREQ_BINS


def test_gradient_flow(model):
    """Ensures that gradients flow through the entire network, from output back to input."""
    # Create input that requires grad
    input_tensor = torch.randn(BATCH_SIZE, INPUT_CHANNELS, FREQ_BINS, requires_grad=True)

    output = model(input_tensor)

    # Compute a dummy loss (magnitude sum)
    loss = output.abs().sum()
    loss.backward()

    # Check Input Gradients
    assert input_tensor.grad is not None, "Input tensor did not receive gradients. Flow is broken."

    # Check Encoder Gradients
    enc_params = list(model.fullband_encoder.parameters())
    if enc_params:
        assert any(
            p.grad is not None for p in enc_params
        ), "FullBandEncoder received no gradients."

    # Check Decoder Gradients
    dec_params = list(model.subband_decoder.parameters())
    if dec_params:
        assert any(p.grad is not None for p in dec_params), "SubBandDecoder received no gradients."


def test_model_weight_update(model, input_tensor):
    """Functional test to verify that weights actually update after an optimizer step."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Create a random complex target
    # We infer the output shape first to match the target
    with torch.no_grad():
        out_shape = model(input_tensor).shape
    target = torch.randn(out_shape, dtype=torch.complex64)

    # Track a specific weight (e.g., from the DPE module or Encoder)
    # We safely grab the first available parameter from the model
    param_to_check = next(model.parameters())
    initial_weight = param_to_check.clone().detach()

    # Training Step
    optimizer.zero_grad()
    output = model(input_tensor)

    # Simple complex distance loss
    loss = (output - target).abs().mean()
    loss.backward()
    optimizer.step()

    final_weight = param_to_check.clone().detach()

    assert not torch.equal(
        initial_weight, final_weight
    ), "Weights did not update after optimization step."
