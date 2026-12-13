"""Controller coordinates and accounting shared by native FSC search."""
import time
import numpy as np
from model.base_training.bandit2 import Task, Controller
from model.reward_support import REWARDS as EIGHT

SHAPES=((2,4),(2,2,8,2),(2,2))


def task(cost=.05):
    return Task(EIGHT,max_observations=4,opportunity=float(cost),mandatory_first_sample=True)


def pack(c):
    if c.pi.shape!=SHAPES[0] or c.q.shape!=SHAPES[1] or c.tau.shape!=SHAPES[2]:
        raise ValueError('Original independent-deadline K2 controller required')
    return np.concatenate([x.ravel() for x in (c.pi,c.q,c.tau)])


def unpack(x):
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=(76,) or not np.isfinite(x).all():raise ValueError('76 finite probability entries required')
    return Controller(x[:8].reshape(SHAPES[0]),x[8:72].reshape(SHAPES[1]),x[72:].reshape(SHAPES[2]))


class LimitReached(Exception):pass


class Budget:
    def __init__(self,seconds,evaluations):
        self.start=time.monotonic();self.seconds=seconds;self.limit=int(evaluations);self.values=0;self.gradients=0;self.history=[]
        self.paused_seconds=0.;self.pause_start=None
    def check(self,n=1):
        if self.values+n>self.limit or self.elapsed>=self.seconds:raise LimitReached('registered wall/evaluation budget reached')
    @property
    def elapsed(self):return (time.monotonic() if self.pause_start is None else self.pause_start)-self.start-self.paused_seconds
    def pause(self):
        if self.pause_start is None:self.pause_start=time.monotonic()
    def resume(self):
        if self.pause_start is not None:self.paused_seconds+=time.monotonic()-self.pause_start;self.pause_start=None
    def record(self,phase,J,**extra):
        self.history.append(dict(phase=phase,J=float(J),seconds=self.elapsed,objective_evaluations=self.values,gradient_evaluations=self.gradients,**extra))
    def summary(self):return dict(seconds=self.elapsed,objective_evaluations=self.values,gradient_evaluations=self.gradients,
        evaluation_limit=self.limit,seconds_limit=self.seconds,gradient_cost_not_assumed_equal_to_value=True)
