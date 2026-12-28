"""Check the frozen network against Colab predictions on ten real test images."""
import numpy as np
import torch
from model import load_model, predict

model = load_model('artifacts/cnn.npz')
data = np.load('artifacts/results.npz')
indices = np.unique(data['truth'], return_index=True)[1]
images = torch.from_numpy(data['examples']).float()/255
probs = predict(model, images)
np.testing.assert_allclose(probs, data['probs'][indices], atol=2e-5)
np.testing.assert_allclose(probs, predict(model, images.rot90(1, (-2, -1))), atol=2e-5)
print('All ten examples passed the reference and rotation checks.')
