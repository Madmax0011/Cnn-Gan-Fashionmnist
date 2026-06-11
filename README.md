# CNN Classification and GAN Image Generation on Fashion MNIST

A PyTorch project exploring CNN-based image classification and generative adversarial networks on the Fashion MNIST dataset. The work covers three progressively complex experiments: baseline and improved CNN classifiers, a fully connected GAN, and a DCGAN-style convolutional upgrade.

---

## Project Structure

```
cnn_gan_fashionmnist.ipynb   # Main notebook — all code, experiments and results
baseline_cnn_best.pth        # Best baseline CNN checkpoint (by validation accuracy)
improved_cnn_best.pth        # Best improved CNN checkpoint (BatchNorm added)
cnn_training_outputs.pth     # CNN training history (loss and accuracy curves)
fc_gan_generator.pth         # Trained FC-GAN generator weights
fc_gan_training_history.npz  # FC-GAN loss curves over 100 epochs
dcgan_generator.pth          # Trained DCGAN generator weights
dcgan_training_history.pth   # DCGAN loss curves over 100 epochs
```

The Fashion MNIST dataset is not included. It will be downloaded automatically via `torchvision.datasets.FashionMNIST` when the notebook is run.

---

## Part 1 — CNN Classifier

Built and compared two 5-layer CNNs on Fashion MNIST (60,000 train / 10,000 test, 10 clothing categories).

**Architecture:** Conv1(32 filters) → Conv2(64) → Conv3(128) → FC1(256) → FC2(10), all with 3×3 kernels, ReLU activations and 2×2 max-pooling after Conv1 and Conv2.

**Improvement:** The improved model added Batch Normalisation (Ioffe & Szegedy, 2015) after every convolutional and hidden FC layer. This was the only change, making the comparison controlled.

**Learning rate sweep:** Four Adam learning rates (0.01, 0.003, 0.001, 0.0003) were tested for 15 epochs on the baseline. `lr=0.0003` gave the best validation accuracy (92.53%) and lowest validation loss, and was used for full 30-epoch training.

| Model | Test Accuracy | Test Loss |
|---|---|---|
| Baseline CNN | 91.78% | 0.2462 |
| Improved CNN (+ BatchNorm) | 92.26% | 0.3907 |

BatchNorm improved test accuracy by 0.48pp and accelerated convergence (100% train accuracy by epoch 30 vs 99.36% for baseline), but also caused earlier overfitting — validation loss diverged upward from epoch 7. Both models exceeded the 90% target. The fixed ImprovedCNN was reused as a frozen evaluation classifier in Parts 2 and 3.

---

## Part 2 — Fully Connected GAN

An unconditional fully connected GAN trained to generate 28×28 Fashion MNIST images from a 32-dimensional Gaussian noise vector.

**Generator:** Linear(32→256)→ReLU → Linear(256→512)→ReLU → Linear(512→784)→Tanh, reshaped to 1×28×28.

**Discriminator:** Linear(784→512)→LeakyReLU(0.2) → Linear(512→256)→LeakyReLU(0.2) → Linear(256→1)→Sigmoid.

**Training:** 100 epochs, Adam with lr=2×10⁻⁴, β₁=0.5, β₂=0.999, strict minimax loss (Goodfellow et al., 2014).

**Results:** Generated images progressed from noise at epoch 1 to recognisable clothing silhouettes by epoch 50–100. Classifier-based evaluation on 1,000 generated samples showed broad class coverage (Shannon entropy 2.2099 ± 0.0097 nats, normalised entropy 0.9597 ± 0.0042 across 3 seeds) without hard mode collapse, but with a consistent Shirt bias (19.6%) partly attributable to classifier confusion among upper-body categories. Mean max-softmax confidence was 0.9342 ± 0.0029, suggesting most outputs were assignable to a known class, though confidence alone does not imply perceptual realism.

---

## Part 3 — DCGAN

Upgraded the Part 2 GAN from fully connected layers to a DCGAN-style convolutional architecture (Radford et al., 2015), keeping all other conditions identical.

**Generator:** Linear(32→256×7×7) → ConvTranspose2d(256→128, 4×4, stride 2) → ConvTranspose2d(128→64, 4×4, stride 2) → Conv2d(64→1, 3×3)→Tanh. BatchNorm2d + ReLU after each upsampling block.

**Discriminator:** Conv2d(1→64, 4×4, stride 2)→LeakyReLU(0.2) → Conv2d(64→128, 4×4, stride 2)→BatchNorm→LeakyReLU(0.2) → flatten → Linear→Sigmoid. Weights initialised from 𝒩(0, 0.02) following DCGAN convention.

**Results:** Trained for 100 epochs (same budget as FC-GAN). The DCGAN produced sharper clothing silhouettes and stronger spatial structure at all checkpoint epochs. Classifier-based entropy improved to 2.2891 ± 0.0035 nats (normalised: 0.9942 ± 0.0015) — higher and more stable than the FC-GAN. Discriminator loss (1.3879 at epoch 100) approached the minimax equilibrium reference of 2log(0.5) ≈ 1.386. The main remaining limitation is that evaluation relied solely on the Task 1 classifier; distribution-level metrics such as FID were not computed.

---

## Requirements

```
torch
torchvision
numpy
matplotlib
```

Install with:

```bash
pip install torch torchvision numpy matplotlib
```

---

## References

- Goodfellow et al. (2014). Generative adversarial nets. *NeurIPS 27*.
- Ioffe & Szegedy (2015). Batch normalization. *ICML 37*, pp. 448–456.
- Kingma & Ba (2015). Adam: A method for stochastic optimization. *ICLR*.
- LeCun et al. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11).
- Nair & Hinton (2010). Rectified linear units improve restricted Boltzmann machines. *ICML*, pp. 807–814.
- Radford et al. (2015). Unsupervised representation learning with deep convolutional generative adversarial networks. *arXiv:1511.06434*.
- Salimans et al. (2016). Improved techniques for training GANs. *NeurIPS 29*.
- Heusel et al. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. *NeurIPS 30*.
