"""Original replay training and independent-bank sizes."""

STAGE_B = dict(epochs=200, train_trials=32768, checkpoint_trials=5000, selection_trials=10000,
               test_trials=20000, batch=256, learning_rate=.003, gradient_clip=10., checkpoint_every=10)
