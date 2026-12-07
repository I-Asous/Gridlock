"""Grid-image observations for neural-network learners.

The tabular learners key a Q-table on the observation vector (positions and flag bits, see
gridlock.env.observation). A network learns better from a picture of the board: one channel per
kind of thing, each an H x W map of 0s and 1s, so a convolution or an MLP can share what it
learns across cells. Channels, in order:

    0 wall   1 goal   2 checkpoint   3 trap   4 switch   5 grass   6 mud   (the level's tiles, fixed)
    7 self   8 other agents   9 objects                                         (from the observation vector)
    10.. one per state flag, all 1s while that flag is on
    then, on a level with gates, the gate clock in binary: one channel per bit, all 1s while it's set
    last: where the other agents were one step earlier (only on levels with more than one agent)

The image is built from the same observation vector the tabular learners see, plus the static
tile layout, so a deep learner observes exactly what they do. Like them it never sees R*, and
it can't tell first visits to checkpoints from repeats.

The last channel shows which way the other agents are moving, which one picture can't: a guard
two cells away might be coming or going. The image is built from the current and the previous
observation (a frame stack of two, for the other agents only). On the first step of an episode
there is no previous observation, and the channel repeats the current positions.
"""

from typing import Optional

import gymnasium
import numpy as np
from gymnasium import spaces

from gridlock.env.grid import Tile
from gridlock.env.observation import ObservationEncoder

TILE_CHANNELS = (Tile.WALL, Tile.GOAL, Tile.CHECKPOINT, Tile.TRAP, Tile.SWITCH, Tile.GRASS, Tile.MUD)
SELF, OTHERS, OBJECTS = len(TILE_CHANNELS), len(TILE_CHANNELS) + 1, len(TILE_CHANNELS) + 2


class GridImage:
    """Turns observation vectors from `encoder` into (channels, height, width) uint8 images of 0s
    and 1s. uint8 keeps them small: DQN's replay buffer stores two per transition, and a 50 x 50
    board in float32 would need about 8 GB for 50,000 transitions. Stable-Baselines3 converts
    them to float before they reach a network (they aren't 0-255 images, so it doesn't rescale)."""

    def __init__(self, grid, encoder: ObservationEncoder, motion: Optional[bool] = None):
        """`motion`: add the previous-positions channel. Default: when there are other agents."""
        self.width, self.height = grid.width, grid.height
        self.n_agents = len(encoder.agent_ids)
        self.n_objects = len(encoder.object_ids)
        self.n_flags = len(encoder.flag_names)
        self.clock_period = encoder.clock_period
        self.clock_bits = (self.clock_period - 1).bit_length() if self.clock_period else 0
        self.motion = self.n_agents > 1 if motion is None else bool(motion)
        self.channels = OBJECTS + 1 + self.n_flags + self.clock_bits + self.motion
        self.static = np.zeros((len(TILE_CHANNELS), self.height, self.width), dtype=np.uint8)
        for y, row in enumerate(grid.tiles):
            for x, tile in enumerate(row):
                if tile in TILE_CHANNELS:
                    self.static[TILE_CHANNELS.index(tile), y, x] = 1
        self.space = spaces.Box(0, 1, (self.channels, self.height, self.width), dtype=np.uint8)

    @classmethod
    def for_scenario(cls, scenario, motion: Optional[bool] = None) -> "GridImage":
        return cls(scenario.grid, ObservationEncoder.for_scenario(scenario), motion=motion)

    def _others(self, obs) -> np.ndarray:
        return np.asarray(obs).ravel()[2:2 * self.n_agents].reshape(-1, 2)

    def __call__(self, obs, previous=None) -> np.ndarray:
        """The image of `obs`; `previous` is the observation one step earlier (None: first step)."""
        obs = np.asarray(obs).ravel()
        image = np.zeros(self.space.shape, dtype=np.uint8)
        image[:len(TILE_CHANNELS)] = self.static
        positions = obs[:2 * (self.n_agents + self.n_objects)].reshape(-1, 2)
        for k, (x, y) in enumerate(positions):
            if x >= self.width or y >= self.height:          # (width, height) means "not on the board"
                continue
            channel = SELF if k == 0 else OTHERS if k < self.n_agents else OBJECTS
            image[channel, y, x] = 1
        flags = 2 * (self.n_agents + self.n_objects)
        for k, bit in enumerate(obs[flags:flags + self.n_flags]):
            if bit:
                image[OBJECTS + 1 + k] = 1
        if self.clock_bits:
            clock = int(obs[flags + self.n_flags])
            for k in range(self.clock_bits):
                if clock >> k & 1:
                    image[OBJECTS + 1 + self.n_flags + k] = 1
        if self.motion:
            for x, y in self._others(obs if previous is None else previous):
                if x < self.width and y < self.height:
                    image[-1, y, x] = 1
        return image


class FrameMemory:
    """Remembers the previous observation within an episode, for GridImage's motion channel."""

    def __init__(self, image: GridImage):
        self.image = image
        self.previous = None

    def reset(self) -> None:
        self.previous = None

    def __call__(self, obs) -> np.ndarray:
        picture = self.image(obs, self.previous)
        self.previous = np.array(obs, copy=True)
        return picture


class GridImageObservation(gymnasium.ObservationWrapper):
    """Wraps a GridlockEnv (or anything whose `unwrapped` has `world.scenario` and `encoder`) so
    observations are GridImage images instead of position vectors."""

    def __init__(self, env: gymnasium.Env):
        super().__init__(env)
        base = env.unwrapped
        self.image = GridImage(base.world.scenario.grid, base.encoder)
        self.memory = FrameMemory(self.image)
        self.observation_space = self.image.space

    def reset(self, **kwargs):
        self.memory.reset()
        return super().reset(**kwargs)

    def observation(self, observation):
        return self.memory(observation)
