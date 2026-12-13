"""Accounting for resumable objective calls."""

import time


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
