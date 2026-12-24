# Yggdrasil

A neural network drawn as a world tree in 3D, training live in your browser.
Orbit around it, look down on it, or stand inside the trunk.

![The tree at about update 380](docs/screenshot.jpg)

- **Trunk:** six hidden layers, with neurons standing around it like staves of a
  barrel. The strands of light are its 1,040 connections, and their brightness
  follows a real number inside the network.
- **Ground:** the function it is learning, in relief. Hills are where it says
  class B, valleys class A, and the pale line is the boundary between them. The
  720 data points lie on it as embers.
- **Leaves:** one per data point, on the crown of its true class. A leaf is
  bright when the network is sure and right, dim when it is unsure, and white
  when it is wrong.
- **Roots:** the two inputs, fed by threads from the point being observed.

## Run it

Open `index.html`. There is nothing to install or build, and nothing is sent
anywhere. If your browser is strict about local files, serve the folder:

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
- The `›` on the left opens training speed, learning rate, data noise, seed, and
  checkpoint import and export.

## How it works

| File | Job |
| --- | --- |
| `js/net.js` | Two-moons data, forward pass, backpropagation, Adam, checkpoints. No DOM. |
| `js/tree.js` | Grows the tree in space: neurons, strands, limbs, leaves, roots, wood. |
| `js/camera.js` | Orbit camera, projection to the screen and back to the ground. |
| `js/render.js` | WebGL 2: smoke, solid wood, strands, landscape, leaves, bloom, tone mapping. |
| `js/app.js` | Training loop, inspection, decision field, loss chart, controls. |

The network is 2-16-15-14-14-13-12-2 with tanh hidden layers and softmax
output, trained by full-batch Adam on 80% of 720 points. In the crown, each limb
is one neuron of the last hidden layer, and its brightness is what that neuron
adds to the class. The drifting smoke, the dark wood, the motes, the sway and
the pulse that climbs the tree are only atmosphere. No 3D library is used.

```
node --test
```

checks the gradients against finite differences, that a felled tree grows back
bit for bit and goes on training identically, and the geometry and camera.

## Credit

This began as a from-scratch recreation of the project shown in
[this reel](https://www.instagram.com/reel/DhVb9RXIdN1/) by
[@neuron.machinelearning](https://www.instagram.com/neuron.machinelearning/),
whose original appears to be an R Shiny app. The idea and the original flat design are
theirs; the code here was written without access to the original source. The third
dimension, the landscape, the leaves and the regrowing are this version's own.
The flat version is in the history, at commit `809f821`.

Typefaces: Marcellus and Alegreya Sans, both under the SIL Open Font License
(see `fonts/`).
