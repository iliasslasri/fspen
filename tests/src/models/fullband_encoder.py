import pytest
import torch

from src.models.components.fullband_encoder import ConvNormELU, FullBandEncoder

# --- Constants for Testing ---
BATCH_SIZE = 4
INPUT_CHANNELS = 2
INPUT_LENGTH = 8192
OUTPUT_CHANNELS = 32
# Total downsampling factor: 2 * 4 * 2 = 16
EXPECTED_DOWNSAMPLING_FACTOR = 16
EXPECTED_OUTPUT_LENGTH = INPUT_LENGTH // EXPECTED_DOWNSAMPLING_FACTOR  # 512


# Use a fixture to initialize the model once per test function
@pytest.fixture(scope="module")
def encoder():
    """Fixture to create and return the FullBandEncoder model."""
    return FullBandEncoder()


@pytest.fixture(scope="module")
def input_tensor():
    """Fixture to create and return a sample input tensor."""
    return torch.randn(BATCH_SIZE, INPUT_CHANNELS, INPUT_LENGTH)


# --- Tests ---


def test_encoder_output_shape(encoder, input_tensor):
    """
    Verifies that the encoder output shape matches the expected dimensions
    after convolution and downsampling.
    """
    output = encoder(input_tensor)
    expected_shape = (BATCH_SIZE, OUTPUT_CHANNELS, EXPECTED_OUTPUT_LENGTH)

    # Use torch.Size for comparison
    assert (
        output.shape == expected_shape
    ), f"Output shape mismatch. Expected {expected_shape}, got {output.shape}"


def test_convnormelu_gradient_flow():
    """
    Ensures that the custom ConvNormELU block is fully differentiable
    and gradients flow back through the LayerNorm and transpose operations.
    """
    in_c, out_c = 2, 4
    kernel, stride = 6, 2
    block = ConvNormELU(in_c, out_c, kernel, stride)

    # Create input tensor that requires gradients
    input_tensor = torch.randn(BATCH_SIZE, in_c, INPUT_LENGTH, requires_grad=True)

    # Forward pass
    output = block(input_tensor)

    # Backward pass using a dummy loss
    dummy_loss = output.sum()
    dummy_loss.backward()

    # Assertions
    # 1. Check if the input tensor received gradients
    assert (
        input_tensor.grad is not None
    ), "Input tensor did not receive gradients. Gradient flow is broken."

    # 2. Check if the weight parameters received gradients
    has_weight_grad = any(p.grad is not None for p in block.parameters())
    assert has_weight_grad, "No parameters in the ConvNormELU block received gradients."


def test_encoder_weight_update(encoder, input_tensor):
    """
    A functional test to verify that the entire encoder's weights change
    after a single optimization step, proving the network is trainable.
    """
    optimizer = torch.optim.Adam(encoder.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    target_tensor = torch.randn(BATCH_SIZE, OUTPUT_CHANNELS, EXPECTED_OUTPUT_LENGTH)

    initial_weight = encoder.convs[0].conv1d.weight.clone().detach()

    # Training Step
    optimizer.zero_grad()
    output = encoder(input_tensor)
    loss = criterion(output, target_tensor)
    loss.backward()
    optimizer.step()

    final_weight = encoder.convs[0].conv1d.weight.clone().detach()

    assert not torch.equal(
        initial_weight, final_weight
    ), "Weights did not update after optimization step."


def test_input_channel_assertion(encoder):
    """
    Tests that the model correctly handles the required input dimensions (C=2).
    """
    with pytest.raises(RuntimeError):
        bad_input = torch.randn(BATCH_SIZE, 3, INPUT_LENGTH)
        encoder(bad_input)
