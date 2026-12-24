# Yggdrasil

A neural network drawn as a world tree in 3D, in your browser. Bring your own
weights and see what your network does with an input, or watch a small one learn.
Orbit around it, look down on it, or stand inside the trunk.

**[Open it in your browser](https://martinez-hub.github.io/yggdrasil/)**

![A network that reads handwritten digits, reading a 4](docs/guest.jpg)

## Bring your own network

Press **Bring your own network**, or drop a file anywhere on the page. It is read
in the browser and sent nowhere. There is an example to try, a small network that
reads handwritten digits.

`.safetensors` is the best format, because it holds nothing but numbers and can
also say which activation you used:

```python
from safetensors.torch import save_file
save_file(model.state_dict(), "model.safetensors", metadata={"activation": "relu"})
```

The dialog has the same for Keras and scikit-learn. `output` (`softmax`, `sigmoid`
or `linear`) and `classes` (`"cat, dog, owl"`) may go into the metadata too.
PyTorch `.pt`, `.pth` and `.bin`, NumPy `.npz`, and `.json` files work as well.
Pickled files are read as data; no code in them is ever run.

**It draws fully connected networks** (`Linear` or `Dense` layers one after
another): 1 to 16 hidden layers, up to 4,096 neurons per layer, 64 outputs and 4
million connections. Of large networks it draws the strongest 4,200 connections
or so, and still computes with all of them, but maps the ground more coarsely. If a network starts with convolutions,
you get the dense layers at its end. Transformers, recurrent networks and
normalization between the layers are refused, because the tree would show numbers
that are not the network's.

**Check the activation.** Most files hold weights and no more, so the page has to
guess what comes after each layer, and a wrong choice gives wrong answers.

Once it is in the tree:

- If the inputs are pixels, draw on the picture or on the ground around the tree
  and watch the answer change. *Neuron* shows what a neuron of the first hidden
  layer looks for.
- Otherwise the ground is the network's answer over any two inputs you choose, and
  sliders set the rest. More than 24 inputs can be pasted.
- Add a `.csv` with one row per data point, and each becomes a leaf on the crown of
  its class, white if the network gets it wrong.

## Watch one learn

![The training tree at about update 380](docs/screenshot.jpg)

The page opens with a small network that is learning to tell two moons apart.

- **Trunk:** the hidden layers, with neurons standing around it like staves of a
  barrel. The strands of light are the connections, and their brightness
  follows a real number inside the network.
- **Ground:** the function it is learning, in relief. Hills are where it says
  class B, valleys class A, and the pale line is the boundary between them. The
  720 data points lie on it as embers.
- **Leaves:** one per data point, on the crown of its true class. A leaf is
  bright when the network is sure and right, dim when it is unsure, and white
  when it is wrong.
- **Roots:** the two inputs, fed by threads from the point being observed.

## Run it

Use the [live page](https://martinez-hub.github.io/yggdrasil/), or open `index.html`
from a copy of this repository. There is nothing to install or build, and nothing is
sent anywhere. If your browser is strict about local files, serve the folder:

```
python3 -m http.server
```

It needs WebGL 2, which every current browser has.

## What you can do

- **Activation, Gradient, Update** choose what the light shows: the signal
  `w · a` for the observed input, the pull of the loss on each weight, or how far
  each weight moved in the last update. Lime is positive, teal is negative. Each
  layer is scaled to its own strongest connections.
- **Point at a neuron or a strand** to isolate it and read its numbers. Click a
  neuron to keep it in the side panel.
- **Drag** to orbit, scroll or pinch to zoom, right-drag or Shift-drag to move.
  Double-click a neuron to fly to it. With the tree focused, the arrow keys and
  `+` `−` do the same. *Above* looks down on the ground, *Inside* looks up from
  within the trunk, and *Turn* circles slowly.
- **Click the ground, a leaf or the decision field** to change the input that the
  tree observes. Switch the field to *Neuron* to see what one neuron responds to.
- **Fell the tree** saves a checkpoint and then sets every live weight to zero.
  The leaves fall. *Regrow from the weights* brings it back and reports the
  largest difference across all 720 predictions, which is 0. After
  `rm -rf checkpoints/` there is nothing left to regrow.
- The `›` on the left opens training speed, learning rate, seed, noise, and
  checkpoint import and export. There you can also plant another network: pick
  moons, rings or spirals, and set the hidden layers, up to ten of them and 4,000
  connections.

## How it works

| File | Job |
| --- | --- |
| `js/net.js` | Forward pass, backpropagation, Adam, checkpoints, the three data sets. No DOM. |
| `js/weights.js` | Reads safetensors, PyTorch, NumPy, JSON and CSV files, and finds the layers in them. |
| `js/open.js` | The dialog for bringing a network. |
| `js/example.js` | The digits example, written by `examples/digits.py`. |
| `js/tree.js` | Grows the tree in space: neurons, strands, limbs, leaves, roots, wood. |
| `js/camera.js` | Orbit camera, projection to the screen and back to the ground. |
| `js/render.js` | WebGL 2: smoke, solid wood, strands, landscape, leaves, bloom, tone mapping. |
| `js/app.js` | Training loop, guests, inspection, decision field, loss chart, controls. |

The network it opens with is 2-16-15-14-14-13-12-2 with tanh hidden layers and softmax
output, trained by full-batch Adam on 80% of 720 points. In the crown, each limb
is one neuron of the last hidden layer, and its brightness is what that neuron
adds to the class. The drifting smoke, the dark wood, the motes, the sway and
the pulse that climbs the tree are only atmosphere. No 3D library is used.

```
node --test
```

checks the gradients against finite differences, that a felled tree grows back
bit for bit and goes on training identically, the geometry and camera, and that
files written by PyTorch, scikit-learn and safetensors get the same answers here
as they do in Python (`test/files/make.py` writes them).

## Credit

This began as a from-scratch recreation of the project shown in
[this reel](https://www.instagram.com/reel/DhVb9RXIdN1/) by
[@neuron.machinelearning](https://www.instagram.com/neuron.machinelearning/),
whose original appears to be an R Shiny app. The idea and the original flat design are
theirs; the code here was written without access to the original source. The third
dimension, the landscape, the leaves and the regrowing are this version's own.
The flat version is in the history, at commit `809f821`.

The example was trained on the
[Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
data by E. Alpaydin and C. Kaynak (UCI Machine Learning Repository, CC BY 4.0), as
it comes with scikit-learn. It gets 96.9% of the 450 images it never saw right.

Typefaces: Marcellus and Alegreya Sans, both under the SIL Open Font License
(see `fonts/`).
