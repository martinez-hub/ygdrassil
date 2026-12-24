# Yggdrasil

A neural network drawn as a world tree, training live in your browser.

![The tree at about update 380](docs/screenshot.jpg)

Two inputs are the roots, six hidden layers are the trunk, and the two output
classes are the crown. Every strand of light is one of the 1,040 connections,
and its brightness follows a real number inside the network.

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
  neuron to keep it in the side panel. Scroll or pinch to zoom, drag to move.
- **Click the decision field** to change the input that the tree observes, or
  switch it to *Neuron* to see what one neuron responds to.
- **Fell the tree** saves a checkpoint and then sets every live weight to zero.
  *Regrow from the weights* brings it back and reports the largest difference
  across all 720 predictions, which is 0. After `rm -rf checkpoints/` there is
  nothing left to regrow.
- The `›` on the left opens training speed, learning rate, data noise, seed, and
  checkpoint import and export.

## How it works

| File | Job |
| --- | --- |
| `js/net.js` | Two-moons data, forward pass, backpropagation, Adam, checkpoints. No DOM. |
| `js/tree.js` | Places the neurons and routes the strands, limbs and roots. |
| `js/render.js` | WebGL 2: smoke, additive strands, bloom, tone mapping. |
| `js/app.js` | Training loop, inspection, decision field, loss chart, controls. |

The network is 2-16-15-14-14-13-12-2 with tanh hidden layers and softmax
output, trained by full-batch Adam on 80% of 720 points. In the crown, each limb
is one neuron of the last hidden layer, and its brightness is what that neuron
adds to the class. The drifting smoke, the dark boughs, the sway and the pulse
that climbs the tree are only atmosphere.

```
node --test
```

checks the gradients against finite differences, and that a felled tree grows
back bit for bit and goes on training identically.

## Credit

A from-scratch recreation of the project shown in
[this reel](https://www.instagram.com/reel/DhVb9RXIdN1/) by
[@neuron.machinelearning](https://www.instagram.com/neuron.machinelearning/),
whose original appears to be an R Shiny app. The design and the idea are theirs;
the code here was written without access to the original source. Layer sizes and
anything not legible in the video are guesses, and felling and regrowing
the tree is an addition based on the reel's caption.

Typefaces: Marcellus and Alegreya Sans, both under the SIL Open Font License
(see `fonts/`).
