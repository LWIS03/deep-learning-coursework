# Deep learning coursework

Three projects by **Lluís Itarte** and **Diego Rodríguez** for *Advanced Concepts in Machine Learning* (MSc in Artificial Intelligence, Maastricht University, autumn 2026). Each notebook holds the code, the results and our analysis.

| Project | Built with | Main result |
|---|---|---|
| [1. Backpropagation from scratch](1-backpropagation-from-scratch/backpropagation_numpy.ipynb) | NumPy | The network invents its own 3-bit code to pass 8 inputs through 3 neurons |
| [2. Convolutional autoencoders](2-convolutional-autoencoders/autoencoders.ipynb) | PyTorch, Weights & Biases | Predicting only the colour channels cuts the colourisation error by 19% |
| [3. Graph neural networks](3-graph-neural-networks/gcn_depth.ipynb) | PyTorch Geometric | Using the citation graph raises test accuracy from 54.7% to 71.2% |

## 1. Backpropagation from scratch

A network with 8 inputs, 3 hidden neurons and 8 outputs learns to copy its input. Everything is written in NumPy: forward pass, gradients, mini-batches and softmax.

<p align="center"><img src="images/hidden_codes.png" alt="Activation of the 3 hidden neurons for each of the 8 inputs; every input has a different pattern" width="520"></p>

- **What it learns.** Each input gets its own pattern in the hidden layer. Reading every neuron as on or off gives the eight possible 3-bit codes.
- **What makes it train well.** We trained 36 configurations 100 times each. tanh converged in almost every run and needed the fewest epochs. ReLU never passed 93%, because a hidden neuron can die and stop learning.

## 2. Convolutional autoencoders

Networks that compress and rebuild CIFAR-10 images (32×32 pixels), and a variant that adds colour to black-and-white images.

<p align="center"><img src="images/colourisation.png" alt="Three test images in black and white, in their original colours, and as coloured by two of the models" width="600"></p>

- **Colourisation.** A network that predicts the full image has to redraw details that were already in the input. Predicting only the colour lowers the test error (MSE) from 0.0067 to 0.0054. A wider network, a different loss or a larger receptive field barely change that (0.0052 to 0.0055). The colours stay faded because a grey pixel does not say whether the car was red or blue.
- **Compression.** In a [grid of 36 configurations](2-convolutional-autoencoders/hyperparameter_sweeps.ipynb), the number of pooling layers matters most. Keeping positions beats adding channels: 2,048 values after one pooling rebuild the images with about half the error of 3,072 values after two.

<p align="center"><img src="images/sweep_latent_space.png" alt="Validation error for every combination of poolings, latent channels and filter size" width="760"></p>

## 3. Graph neural networks

Sorting 169,343 arXiv papers into 40 topics (`ogbn-arxiv`), from their text and the citations between them.

<p align="center"><img src="images/gcn_depth.png" alt="Accuracy levels off after two layers while training time and parameters keep growing" width="760"></p>

- **The graph helps.** A graph convolutional network reaches 71.2% test accuracy. An MLP with the same 110,120 parameters, which only sees the text, stays at 54.7%.
- **Depth does not.** From 2 to 8 layers, accuracy stays within one point (70.2% to 71.1%) while training takes six times longer.

## Run it

```bash
pip install -r requirements.txt
jupyter lab
```

- Project 1 runs on any laptop. The full set of experiments trains 4,500 tiny networks, so it takes a while. For a quick look, lower `RUNS`.
- Projects 2 and 3 are meant for a GPU. They download CIFAR-10 and `ogbn-arxiv` the first time.
- `hyperparameter_sweeps.ipynb` logs its runs to Weights & Biases, so it asks for an account.

## Limitations

Every autoencoder and every GCN depth was trained once. Training the same autoencoder twice moved the error by 0.0002, so smaller differences mean little.

## Credits

Project 3 starts from the course notebook, which adapts Colab 2 of [Stanford's CS224W](https://web.stanford.edu/class/cs224w/). This repository keeps only our own experiment and the code it needs, not the assignment texts.
