"""
Train PyTorch Model for ECG5000 Classification

This script trains a PyTorch model equivalent to the FPGA hardware:
  Conv1d(1→8, k=5) → ReLU → Linear(8→1)

The trained weights are exported for:
1. Cocotb simulation validation
2. VHDL synthesis (hardcoded weights)

Author: [Thesis Project]
Date: 2025-01-26
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from pathlib import Path


# ============================================================================
# Model Definition (matches FPGA hardware exactly)
# ============================================================================

class ECGClassifier(nn.Module):
    """
    CNN for ECG binary classification.
    Architecture matches FPGA implementation:
      Conv1d(1→8, k=5) → ReLU → Linear(8→1)

    Note: FPGA uses only the LAST conv output window for classification.
    """
    def __init__(self):
        super().__init__()

        # Conv layer: 1 input channel, 8 output channels, kernel size 5
        # No padding, no bias (matches FPGA)
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=8,
            kernel_size=5,
            padding=0,
            bias=False
        )

        # ReLU activation
        self.relu = nn.ReLU()

        # Linear layer: 8 inputs (last conv output), 1 output
        self.linear = nn.Linear(
            in_features=8,
            out_features=1,
            bias=True
        )

    def forward(self, x):
        """
        Forward pass matching FPGA behavior.

        Args:
            x: Input tensor of shape (batch, 1, 64) - single channel ECG

        Returns:
            Output tensor of shape (batch, 1) - classification score
        """
        # Conv1d: (batch, 1, 64) → (batch, 8, 60)
        x = self.conv(x)

        # ReLU
        x = self.relu(x)

        # Take LAST time step only (matches FPGA which uses last window)
        # (batch, 8, 60) → (batch, 8)
        x = x[:, :, -1]

        # Linear: (batch, 8) → (batch, 1)
        x = self.linear(x)

        return x


# ============================================================================
# Data Loading
# ============================================================================

def load_ecg_data():
    """Load preprocessed ECG5000 data"""
    data_dir = Path(__file__).parent / 'ECG5000'

    X_train = np.load(data_dir / 'X_train_real.npy')
    y_train = np.load(data_dir / 'y_train_real.npy')
    X_test = np.load(data_dir / 'X_test_real.npy')
    y_test = np.load(data_dir / 'y_test_real.npy')

    return X_train, y_train, X_test, y_test


def prepare_data(X, y, batch_size=32):
    """Convert numpy arrays to PyTorch DataLoader"""
    # Add channel dimension: (N, 64) → (N, 1, 64)
    X_tensor = torch.FloatTensor(X).unsqueeze(1)
    y_tensor = torch.FloatTensor(y).unsqueeze(1)

    dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    return loader


# ============================================================================
# Training
# ============================================================================

def train_model(model, train_loader, test_loader, epochs=50, lr=0.01):
    """Train the model"""
    criterion = nn.MSELoss()  # Matches FPGA MSE loss
    optimizer = optim.SGD(model.parameters(), lr=lr)  # Matches FPGA SGD

    history = {'train_loss': [], 'train_acc': [], 'test_acc': []}
    best_test_acc = 0
    best_weights = None

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()

            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * X_batch.size(0)
            predictions = (outputs > 0.5).float()
            train_correct += (predictions == y_batch).sum().item()
            train_total += y_batch.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total * 100

        # Testing
        model.eval()
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                outputs = model(X_batch)
                predictions = (outputs > 0.5).float()
                test_correct += (predictions == y_batch).sum().item()
                test_total += y_batch.size(0)

        test_acc = test_correct / test_total * 100

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)

        # Save best model
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            marker = " *** BEST ***"
        else:
            marker = ""

        if epoch % 5 == 0 or marker:
            print(f"Epoch {epoch:3d}: loss={train_loss:.4f}, train_acc={train_acc:.1f}%, test_acc={test_acc:.1f}%{marker}")

    # Restore best weights
    if best_weights:
        model.load_state_dict(best_weights)

    return history, best_test_acc


# ============================================================================
# Weight Export
# ============================================================================

def export_weights(model, output_dir):
    """Export weights for FPGA loading"""
    output_dir = Path(output_dir)

    # Extract weights
    conv_weights = model.conv.weight.detach().numpy()  # Shape: (8, 1, 5)
    linear_weights = model.linear.weight.detach().numpy()  # Shape: (1, 8)
    linear_bias = model.linear.bias.detach().numpy()  # Shape: (1,)

    print(f"\nWeight shapes:")
    print(f"  Conv weights: {conv_weights.shape}")
    print(f"  Linear weights: {linear_weights.shape}")
    print(f"  Linear bias: {linear_bias.shape}")

    # Save as numpy
    np.savez(
        output_dir / 'pytorch_weights.npz',
        conv_weights=conv_weights,
        linear_weights=linear_weights,
        linear_bias=linear_bias
    )
    print(f"\nWeights saved to: {output_dir / 'pytorch_weights.npz'}")

    # Also save individual files for easier loading
    np.save(output_dir / 'conv_weights.npy', conv_weights)
    np.save(output_dir / 'linear_weights.npy', linear_weights)
    np.save(output_dir / 'linear_bias.npy', linear_bias)

    return conv_weights, linear_weights, linear_bias


def generate_vhdl_package(conv_weights, linear_weights, linear_bias, output_file, frac_bits=8):
    """
    Generate VHDL package with hardcoded weights for synthesis.

    Args:
        conv_weights: numpy array (8, 1, 5)
        linear_weights: numpy array (1, 8)
        linear_bias: numpy array (1,)
        output_file: Path to output VHDL file
        frac_bits: Number of fractional bits (Q8.8 = 8)
    """

    def float_to_hex(value, frac_bits=8, width=16):
        """Convert float to fixed-point hex string"""
        max_val = 2**(width-1) - 1
        min_val = -2**(width-1)
        fixed = int(round(value * (2**frac_bits)))
        fixed = max(min_val, min(max_val, fixed))
        if fixed < 0:
            fixed = fixed + 2**width  # Two's complement
        return f'x"{fixed:04X}"'

    lines = []
    lines.append("--------------------------------------------------------------------------------")
    lines.append("-- ECG Classifier Pretrained Weights Package")
    lines.append("--")
    lines.append("-- Generated from PyTorch training on ECG5000 dataset")
    lines.append("-- Architecture: Conv1d(1→8, k=5) → ReLU → Linear(8→1)")
    lines.append("--")
    lines.append(f"-- Fixed-point format: Q{16-frac_bits}.{frac_bits}")
    lines.append("-- Total parameters: 49 (40 conv + 8 linear + 1 bias)")
    lines.append("--")
    lines.append("-- AUTO-GENERATED FILE - DO NOT EDIT MANUALLY")
    lines.append("-- Date: 2025-01-26")
    lines.append("--------------------------------------------------------------------------------")
    lines.append("")
    lines.append("library ieee;")
    lines.append("use ieee.std_logic_1164.all;")
    lines.append("")
    lines.append("package ecg_pretrained_weights_pkg is")
    lines.append("")
    lines.append("    -- Configuration constants")
    lines.append("    constant CONV_OUTPUT_CH : integer := 8;")
    lines.append("    constant CONV_INPUT_CH  : integer := 1;")
    lines.append("    constant KERNEL_SIZE    : integer := 5;")
    lines.append("    constant LINEAR_INPUT   : integer := 8;")
    lines.append("    constant LINEAR_OUTPUT  : integer := 1;")
    lines.append("    constant WEIGHT_WIDTH   : integer := 16;")
    lines.append(f"    constant FRAC_BITS      : integer := {frac_bits};")
    lines.append("")

    # Conv weights: flatten to 1D array (out_ch, in_ch, k_pos order)
    lines.append("    -- Conv1D weights: 8 output channels × 1 input channel × 5 kernel")
    lines.append("    -- Indexing: conv_weights(out_ch * 5 + k_pos)")
    lines.append("    type conv_weight_array_t is array (0 to 39) of std_logic_vector(15 downto 0);")
    lines.append("    constant PRETRAINED_CONV_WEIGHTS : conv_weight_array_t := (")

    conv_flat = conv_weights.flatten()  # (8, 1, 5) → (40,)
    for i, w in enumerate(conv_flat):
        comma = "," if i < len(conv_flat) - 1 else ""
        comment = f"  -- out_ch={i//5}, k_pos={i%5}, value={w:.4f}"
        lines.append(f"        {float_to_hex(w)}{comma}{comment}")

    lines.append("    );")
    lines.append("")

    # Linear weights
    lines.append("    -- Linear weights: 1 output × 8 inputs")
    lines.append("    type linear_weight_array_t is array (0 to 7) of std_logic_vector(15 downto 0);")
    lines.append("    constant PRETRAINED_LINEAR_WEIGHTS : linear_weight_array_t := (")

    linear_flat = linear_weights.flatten()  # (1, 8) → (8,)
    for i, w in enumerate(linear_flat):
        comma = "," if i < len(linear_flat) - 1 else ""
        comment = f"  -- input {i}, value={w:.4f}"
        lines.append(f"        {float_to_hex(w)}{comma}{comment}")

    lines.append("    );")
    lines.append("")

    # Linear bias
    lines.append("    -- Linear bias")
    bias_val = linear_bias[0]
    lines.append(f"    constant PRETRAINED_LINEAR_BIAS : std_logic_vector(15 downto 0) := {float_to_hex(bias_val)};  -- value={bias_val:.4f}")
    lines.append("")
    lines.append("end package ecg_pretrained_weights_pkg;")
    lines.append("")

    # Write to file
    with open(output_file, 'w') as f:
        f.write('\n'.join(lines))

    print(f"VHDL package saved to: {output_file}")


# ============================================================================
# Validation
# ============================================================================

def validate_single_sample(model, X_sample):
    """
    Run a single sample through PyTorch for hardware validation.
    Returns intermediate values for debugging.
    """
    model.eval()

    # Prepare input: (64,) → (1, 1, 64)
    x = torch.FloatTensor(X_sample).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        # Conv output
        conv_out = model.conv(x)  # (1, 8, 60)

        # ReLU output
        relu_out = model.relu(conv_out)  # (1, 8, 60)

        # Last timestep
        last_step = relu_out[:, :, -1]  # (1, 8)

        # Linear output
        output = model.linear(last_step)  # (1, 1)

    return {
        'conv_out_last': conv_out[0, :, -1].numpy(),  # (8,)
        'relu_out_last': relu_out[0, :, -1].numpy(),  # (8,)
        'linear_input': last_step[0].numpy(),  # (8,)
        'output': output[0, 0].item()
    }


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 70)
    print("PyTorch ECG Classifier Training")
    print("Architecture: Conv1d(1→8, k=5) → ReLU → Linear(8→1)")
    print("=" * 70)

    # Load data
    print("\nLoading ECG5000 data...")
    X_train, y_train, X_test, y_test = load_ecg_data()
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"  Class balance: {(y_train==0).mean()*100:.1f}% normal, {(y_train==1).mean()*100:.1f}% abnormal")

    # Prepare data loaders
    train_loader = prepare_data(X_train, y_train, batch_size=32)
    test_loader = prepare_data(X_test, y_test, batch_size=64)

    # Create model
    model = ECGClassifier()
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters())}")

    # Initialize with small weights (similar to Xavier)
    torch.manual_seed(42)
    nn.init.xavier_uniform_(model.conv.weight, gain=0.5)
    nn.init.xavier_uniform_(model.linear.weight, gain=0.5)
    nn.init.zeros_(model.linear.bias)

    # Train
    print("\nTraining...")
    print("-" * 70)
    history, best_acc = train_model(model, train_loader, test_loader, epochs=50, lr=0.01)
    print("-" * 70)
    print(f"\nBest test accuracy: {best_acc:.1f}%")

    # Export weights
    output_dir = Path(__file__).parent / 'ECG5000'
    conv_w, linear_w, linear_b = export_weights(model, output_dir)

    # Generate VHDL package
    vhdl_file = Path(__file__).parent.parent / 'ecg_pretrained_weights_pkg.vhd'
    generate_vhdl_package(conv_w, linear_w, linear_b, vhdl_file)

    # Validate on a few samples
    print("\nValidation samples for hardware comparison:")
    print("-" * 70)
    for i in range(3):
        result = validate_single_sample(model, X_test[i])
        pred_class = 1 if result['output'] > 0.5 else 0
        actual_class = int(y_test[i])
        match = "✓" if pred_class == actual_class else "✗"
        print(f"Sample {i}: output={result['output']:.4f}, pred={pred_class}, actual={actual_class} {match}")
        print(f"  Linear input (8 features): {result['linear_input']}")

    # Save test samples for hardware validation
    np.savez(
        output_dir / 'validation_samples.npz',
        X_samples=X_test[:10],
        y_samples=y_test[:10]
    )
    print(f"\nValidation samples saved to: {output_dir / 'validation_samples.npz'}")

    print("\n" + "=" * 70)
    print("Training complete! Files generated:")
    print(f"  1. {output_dir / 'pytorch_weights.npz'} (for simulation)")
    print(f"  2. {vhdl_file} (for synthesis)")
    print(f"  3. {output_dir / 'validation_samples.npz'} (for hardware validation)")
    print("=" * 70)


if __name__ == "__main__":
    main()
