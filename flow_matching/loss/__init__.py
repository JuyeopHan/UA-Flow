# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from .aleatoric import aleatoric_loss, AleatoricLossOutput

__all__ = [
    "AleatoricLossOutput",
    "aleatoric_loss",
]
