#!/usr/bin/env python3
"""Fit a sinusoidal fracture model to black fracture pixels in a binary mask.

The model is  y(x) = R * sin(2 * pi * x / P + beta) + C.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.optimize import curve_fit


def sine_function(x, R, P, beta, C):
    return R * np.sin(2 * np.pi * x / P + beta) + C


def main():
    parser = argparse.ArgumentParser(description="Fit a sinusoid to fracture pixels.")
    parser.add_argument("--input", default="data/q2/sample_mask.jpeg", help="Binary mask (black = fracture)")
    parser.add_argument("--output", default="figures/q2_fit_example.png", help="Output figure")
    parser.add_argument("--period", type=float, default=94.25, help="Initial borehole perimeter (mm)")
    args = parser.parse_args()

    img = Image.open(args.input).convert("L")
    img_array = np.array(img)
    black_pixels = np.argwhere(img_array == 0)

    x_data = black_pixels[:, 1]  # X coordinate
    y_data = black_pixels[:, 0]  # Y coordinate

    initial_guess = [
        np.max(y_data) - np.min(y_data),
        args.period,
        0,
        np.mean(y_data),
    ]
    params, _ = curve_fit(sine_function, x_data, y_data, p0=initial_guess)

    x_fit = np.linspace(np.min(x_data), np.max(x_data), 1000)
    y_fit = sine_function(x_fit, *params)

    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(6, 6))
    plt.scatter(x_data, y_data, color="black", s=1, label="Data")
    plt.plot(x_fit, y_fit, color="red", label="Fitted sinusoid")
    plt.title("Sinusoidal fracture fit")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches="tight")

    print("Fitted parameters:")
    print(f"Amplitude R: {params[0]:.4f}")
    print(f"Period P: {params[1]:.4f}")
    print(f"Phase beta: {params[2]:.4f}")
    print(f"Center line C: {params[3]:.4f}")


if __name__ == "__main__":
    main()
