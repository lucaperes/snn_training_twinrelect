import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import tonic
import torch
from snntorch import spikeplot as splt
from snntorch import spikegen

# plt.rcParams["animation.html"] = "jshtml"


def plot_animation(frames, figsize=None, show=False):
    # Adapted from Tonic

    frames = frames.clip(0, 1)
    fig = plt.figure(figsize=figsize)

    # Check to see if you have polarity dimension
    if frames.shape[1] == 2:
        rgb = np.zeros((frames.shape[0], 3, *frames.shape[2:]))
        rgb[:, 1:, ...] = frames
        frames = rgb
    # Move the polarity axist to the end
    if frames.shape[1] in [1, 2, 3]:
        frames = np.moveaxis(frames, 1, 3)
    ax = plt.imshow(frames[0])
    plt.axis("off")

    def animate(frame):
        ax.set_data(frame)
        return ax

    anim = animation.FuncAnimation(fig, animate, frames=frames, interval=100)
    if show:
        plt.show()

    return anim


def plot_spikes_3d(spikes):
    fig = plt.figure(figsize=(8, 8))

    ax = fig.add_subplot(projection="3d")

    p_spikes = spikes[0, ...]
    n_spikes = spikes[1, ...]

    xp, yp, tp = p_spikes.nonzero()
    xn, yn, tn = n_spikes.nonzero()

    ax.scatter(
        xs=xp,
        zs=yp,
        ys=tp,
        s=10,
        c="green",
    )
    ax.scatter(
        xs=xn,
        zs=yn,
        ys=tn,
        s=10,
        c="blue",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_zlabel("y")


def plot_digit(x: torch.Tensor, timestep=0, index=0):
    """Plots the the output of a digit"""
    plt.imshow(x.cpu().detach()[index][timestep].reshape(28, 28))
    plt.title(f"Digit at index {index} at timestep: {timestep}")
    plt.show()


def animate_digit(x: torch.Tensor, index=0):
    """Animate a digit"""  # Assumes batch is second dimension
    # x = torch.moveaxis(x, 1, 0)
    frames = x.cpu().detach()[index, ...].numpy()
    if len(frames.shape) < 3:
        frames = np.expand_dims(frames, -1)
    animation = tonic.utils.plot_animation(frames=frames)
    plt.show()
    return animation


def animate_output(x: torch.Tensor, index=0):
    """Animate output"""
    # Assumes batch is first dimension
    frames = x.cpu().detach()[index, ...].numpy()
    if len(frames.shape) < 3:
        frames = np.expand_dims(frames, -1)
    animation = tonic.utils.plot_animation(frames=frames)
    return animation


def plot_output(x: torch.Tensor, index=0):
    """Plots the output of the model"""
    # Assumes batch is second dimension
    frames = x.cpu().detach()[:, index, ...].numpy().T
    plt.imshow(frames)
    plt.xlabel("time")
    plt.ylabel("neuron")
    plt.colorbar()
    plt.show()


def plot_loss_history(loss_history: list, label):
    """Plots the loss history of the model"""
    plt.plot(loss_history, label=label)
    plt.xlabel("Batch")
    plt.ylabel("Loss")
    plt.show(block=True)


def plot_accuracy_history(accuracy_history: list, label):
    """Plots the accuracy history of the model"""
    plt.plot(accuracy_history, label=label)
    plt.xlabel("Batch")
    plt.ylabel("Accuracy")
    plt.show(block=True)

def plot_neuron_activity(cur, mem, spk, thr_line=False, vline=False, title=False, ylim_max1=1.25, ylim_max2=1.25):
  # Generate Plots
  fig, ax = plt.subplots(3, figsize=(8,6), sharex=True, 
                        gridspec_kw = {'height_ratios': [1, 1, 0.4]})

  # Plot input current
  ax[0].plot(cur, c="tab:orange")
  ax[0].set_ylim([0, ylim_max1])
  ax[0].set_xlim([0, 200])
  ax[0].set_ylabel("Input Current ($I_{in}$)")
  if title:
    ax[0].set_title(title)

  # Plot membrane potential
  ax[1].plot(mem)
  ax[1].set_ylim([0, ylim_max2]) 
  ax[1].set_ylabel("Membrane Potential ($U_{mem}$)")
  if thr_line:
    ax[1].axhline(y=thr_line, alpha=0.25, linestyle="dashed", c="black", linewidth=2)
  plt.xlabel("Time step")

  # Plot output spike using spikeplot
  splt.raster(spk, ax[2], s=400, c="black", marker="|")
  if vline:
    ax[2].axvline(x=vline, ymin=0, ymax=6.75, alpha = 0.15, linestyle="dashed", c="black", linewidth=2, zorder=0, clip_on=False)
  plt.ylabel("Output spikes")
  plt.yticks([]) 

  plt.show()

def plot_small_network_activity(cur1, cur2, mem, spk, thr_line=False, vline=False, title=False, ylim_max1=1.25, ylim_max2=1.25):
  # Generate Plots
  fig, ax = plt.subplots(6, figsize=(8,10), sharex=True, 
                        gridspec_kw = {'height_ratios': [1, 1, 1, 1, 1, 1]})

  # Plot input current
  ax[0].plot(cur1, c="tab:orange")
  ax[0].set_ylim([0, ylim_max1])
  ax[0].set_xlim([0, 200])
  ax[0].set_ylabel("N1 Input Current")
  if title:
    ax[0].set_title(title)

# Plot input current
  ax[1].plot(cur2, c="tab:orange")
  ax[1].set_ylim([0, ylim_max1])
  ax[1].set_xlim([0, 200])
  ax[1].set_ylabel("N2 Input Current N2")

  # Plot membrane potential
  ax[2].plot(mem[0])
  ax[2].set_ylim([0, ylim_max2]) 
  ax[2].set_ylabel("N1 membrane")
  if thr_line:
    ax[2].axhline(y=thr_line, alpha=0.25, linestyle="dashed", c="black", linewidth=2)
  plt.xlabel("Time step")

    # Plot membrane potential
  ax[3].plot(mem[1])
  ax[3].set_ylim([0, ylim_max2]) 
  ax[3].set_ylabel("N2 Membrane")
  if thr_line:
    ax[3].axhline(y=thr_line, alpha=0.25, linestyle="dashed", c="black", linewidth=2)
  plt.xlabel("Time step")

    # Plot membrane potential
  ax[4].plot(mem[2])
  ax[4].set_ylim([0, ylim_max2]) 
  ax[4].set_ylabel("Nout Membrane")
  if thr_line:
    ax[4].axhline(y=thr_line, alpha=0.25, linestyle="dashed", c="black", linewidth=2)
  plt.xlabel("Time step")

  # Plot output spike using spikeplot
  splt.raster(spk, ax[5], s=400, c="black", marker="|")
  if vline:
    ax[5].axvline(x=vline, ymin=0, ymax=6.75, alpha = 0.15, linestyle="dashed", c="black", linewidth=2, zorder=0, clip_on=False)
  plt.ylabel("Output spikes")
  plt.yticks([]) 

  plt.show()