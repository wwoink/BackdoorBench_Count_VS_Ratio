'''
Example images of the SIG trigger for the presentation's "What is a backdoor attack?" slide.

Run from the repository root:

    uv run python experiments/plot_trigger_examples.py

Writes to results/slides/:
  plane_clean.png  a clean CIFAR-10 test airplane (class 0, the target class)
  plane_sig.png    the same airplane with the SIG trigger, as a poisoned training image looks
  cat_sig.png      a test cat with the same trigger, as an attacker would use it at test time

The trigger is BackdoorBench's own SIG transform with the defaults used in every run
(delta = 40, f = 6, from config/attack/sig/default.yaml). Images are 32x32 and are
enlarged to 320x320 with nearest-neighbour scaling so the pixels stay sharp.
'''

import os
import sys

sys.path = ['./'] + sys.path

import numpy as np
from PIL import Image
from torchvision.datasets import CIFAR10

from utils.bd_img_transform.sig import sigTriggerAttack

OUT = os.path.join('results', 'slides')
AIRPLANE, CAT = 0, 3


def nth_image(dataset, label, n):
    '''The n-th test image of the given class, as a 32x32x3 uint8 array.'''
    indices = [i for i, y in enumerate(dataset.targets) if y == label]
    return np.array(dataset[indices[n]][0])


def save(array, name):
    Image.fromarray(array).resize((320, 320), Image.NEAREST).save(os.path.join(OUT, name))


def main():
    os.makedirs(OUT, exist_ok=True)
    test = CIFAR10('./data/cifar10', train=False, download=False)
    trigger = sigTriggerAttack(delta=40, f=6)
    plane = nth_image(test, AIRPLANE, 3)
    cat = nth_image(test, CAT, 0)
    save(plane, 'plane_clean.png')
    save(trigger(plane), 'plane_sig.png')
    save(trigger(cat), 'cat_sig.png')
    print(f'wrote {OUT}/plane_clean.png, plane_sig.png, cat_sig.png')


if __name__ == '__main__':
    main()
