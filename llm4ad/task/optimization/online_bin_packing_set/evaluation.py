from __future__ import annotations
import sys

sys.path.append('../../')
from typing import Any
import numpy as np
import matplotlib.pyplot as plt

from llm4ad.base import Evaluation
from llm4ad.task.optimization.online_bin_packing_set.template import template_program, task_description
import pickle as pkl
import re
from typing import Optional, Tuple, List, Any, Set

__all__ = ['OBPSEvaluation']


class OBPSEvaluation(Evaluation):
    """Evaluator for online bin packing problem."""

    def __init__(self, timeout_seconds=60,
                 n_instances=10000,
                 training_datasets=None,
                 testing_datasets=None,
                 whocall='eohs',
                 **kwargs):
        """
        Args:
            - 'data_file' (str): The data file to load (default is 'weibull_5k_train.pkl').
            - 'data_key' (str): The key of the data to load (default is 'data_key').

        Raises:
            AttributeError: If the data key does not exist.
            FileNotFoundError: If the specified data file is not found.
        """

        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=timeout_seconds
        )

        self.n_instances = n_instances
        self.whocall = whocall
        self._mode = kwargs.get('run_mode', 'Training')

        self._training_instances_number = 0
        self.instance_set = {}

        for training_dataset in training_datasets:
            loaded_instances = pkl.load(open(training_dataset, 'rb'))
            for k, v in loaded_instances.items():
                self.instance_set[self._training_instances_number] = v
                self._training_instances_number += 1

        self.instance_id_set = tuple(self.instance_set.keys())

        self._testing_instances_number = 0
        self.ins_to_be_solve_set = {}
        for testing_dataset in testing_datasets:
            loaded_instances = pkl.load(open(testing_dataset, 'rb'))
            for k, v in loaded_instances.items():
                self.ins_to_be_solve_set[self._testing_instances_number] = v
                self._testing_instances_number += 1

        self.to_be_solve_instance_id_set = tuple(self.ins_to_be_solve_set.keys())

        if self._mode == 'Training' and not self.instance_set:
            # 使用更标准的 Python 异常处理
            raise ValueError("没有提供Training实例集 (instance_set)，无法进行评估。")

        if self._mode == 'Using' and not self.ins_to_be_solve_set:
            # 使用更标准的 Python 异常处理
            raise ValueError("没有提供Testing实例集 (ins_to_be_solve_set)，无法进行评估。")

        if self._mode == 'Combined' and (not self.instance_set or not self.ins_to_be_solve_set):
            # 使用更标准的 Python 异常处理
            raise ValueError("缺少Training或Testing实例集 ，无法进行评估。")


    def evaluate_program(self, program_str: str, callable_func: callable, **kwargs) -> Any | None:
        ins_to_be_evaluated_id = kwargs.get('ins_to_be_evaluated_id', None)
        training_mode = kwargs.get('training_mode', True)
        return self.evaluate(callable_func, ins_to_be_evaluated_id, training_mode)

    def plot_solution(self, bins_packed: np.ndarray, items: list, capacity: int, max_unused_bins: int = 5):
        """
        Plot the solution of the 1D Online Bin Packing Problem, omitting unused bins.

        Args:
            bins_packed: A numpy array of remaining capacities in the bins after packing.
            items: A list of item sizes.
            capacity: The capacity of each bin.
            max_unused_bins: Maximum number of unused bins to include in the plot (for sampling).
        """
        # Calculate the number of bins used
        num_bins = (bins_packed != capacity).sum()

        #
        n_show = 15

        # Check for empty bins or invalid inputs
        if num_bins == 0:
            print("No bins used.")
            return
        if len(items) == 0:
            print("No items to pack.")
            return

        # Track which items are assigned to which bins
        item_assignment = [[] for _ in range(len(bins_packed))]
        current_bin = 0
        current_position = 0

        for item in items:
            if current_bin >= len(bins_packed):
                break  # No more bins available
            if current_position + item <= capacity - bins_packed[current_bin]:
                item_assignment[current_bin].append((current_position, item))
                current_position += item
            else:
                current_bin += 1
                current_position = 0
                if current_bin >= len(bins_packed):
                    break
                item_assignment[current_bin].append((current_position, item))
                current_position += item

        # Filter out bins with no items
        bins_with_items = [bin_idx for bin_idx, items_in_bin in enumerate(item_assignment) if items_in_bin]

        # Include a sample of unused bins (if any)
        unused_bins = [bin_idx for bin_idx, items_in_bin in enumerate(item_assignment) if not items_in_bin]
        if unused_bins:
            unused_bins_sample = unused_bins[:max_unused_bins]  # Sample a subset of unused bins
            bins_to_plot = bins_with_items + unused_bins_sample
        else:
            bins_to_plot = bins_with_items

        bins_to_plot = bins_to_plot[:n_show]

        # Adjust figure size based on the number of bins to plot
        bin_height = 0.5  # Height per bin in inches
        fig_height = max(3, len(bins_to_plot) * bin_height)  # Minimum height of 3 inches

        # Create a figure and axis
        fig, ax = plt.subplots(figsize=(10, fig_height))

        # Plot each bin and its items
        for plot_idx, bin_idx in enumerate(bins_to_plot):
            # Plot the bin as a horizontal bar
            ax.barh(plot_idx, capacity, height=0.6, color='lightgray', edgecolor='black',
                    label='Bin' if plot_idx == 0 else None)

            # Plot the items packed into the bin (if any)
            for position, item in item_assignment[bin_idx]:
                ax.barh(plot_idx, item, left=position, height=0.6, color='skyblue', edgecolor='black')

        # Set axis labels and title
        ax.set_yticks(range(len(bins_to_plot)))
        ax.set_yticklabels([f'Bin {bin_idx + 1}' for bin_idx in bins_to_plot])
        ax.set_xlabel('Capacity')
        ax.set_title('1D Online Bin Packing Solution')

        # Add a legend
        ax.legend(['Bin', 'Item'], loc='upper right')

        # Adjust layout to prevent overlap
        plt.tight_layout()

        # Show the plot
        plt.show()

    def get_valid_bin_indices(self, item: float, bins: np.ndarray) -> np.ndarray:
        """Returns indices of bins in which item can fit."""
        return np.nonzero((bins - item) >= 0)[0]

    def online_binpack(self,
                       items: tuple[float, ...], bins: np.ndarray, priority: callable
                       ) -> tuple[list[list[float, ...], ...], np.ndarray]:
        """Performs online binpacking of `items` into `bins`."""
        # Track which items are added to each bin.
        packing = [[] for _ in bins]
        # Add items to bins.
        for item in items:
            # Extract bins that have sufficient space to fit item.
            valid_bin_indices = self.get_valid_bin_indices(item, bins)
            # Score each bin based on heuristic.
            priorities = priority(item, bins[valid_bin_indices])
            # Add item to bin with highest priority.
            best_bin = valid_bin_indices[np.argmax(priorities)]
            bins[best_bin] -= item
            packing[best_bin].append(item)
        # Remove unused bins from packing.
        packing = [bin_items for bin_items in packing if bin_items]
        return packing, bins

    def evaluate_single(self, priority: callable, instance_information=None):

        capacity = instance_information['capacity']
        items = instance_information['items']
        # Create num_items bins so there will always be space for all items,
        # regardless of packing order. Array has shape (num_items,).
        bins = np.array([capacity for _ in range(instance_information['num_items'])])
        # Pack items into bins and return remaining capacity in bins_packed, which
        # has shape (num_items,).
        _, bins_packed = self.online_binpack(items, bins, priority)

        lb = int(np.sum(items) / capacity + 0.5)
        score = float(-((bins_packed != capacity).sum() - lb) / lb)
        return score

    def evaluate(self, priority: callable, ins_to_be_evaluated_id: Set | List | None=None, training_mode=True) -> Optional[dict, list]:

        """Evaluate heuristic function on a set of online binpacking instances."""
        # List storing number of bins used for each instance.

        ins_to_be_evaluated_set = self.instance_set
        if not training_mode:
            ins_to_be_evaluated_set = self.ins_to_be_solve_set

        if not ins_to_be_evaluated_id:
            ins_to_be_evaluated_id = set(self.instance_set.keys())
            if not training_mode:
                ins_to_be_evaluated_id = set(self.ins_to_be_solve_set.keys())

        num_bins = []
        instance_performance = {}
        n = 0

        for ins_id in ins_to_be_evaluated_id:
            instance_infomation = ins_to_be_evaluated_set[ins_id]
            each_evaluate_result = self.evaluate_single(priority, instance_information=instance_infomation)
            num_bins.append(each_evaluate_result)
            n = n + 1

            instance_performance[ins_id] = {
                'score': each_evaluate_result
            }

            if n > self.n_instances:
                break

        if self.whocall in ['eohs']:
            return (num_bins, instance_performance)
        elif self.whocall in ['dyca']:
            return {'all_ins_performance': instance_performance}
        else:
            return np.mean(num_bins)
        # Score of heuristic function is negative of average number of bins used
        # across instances (as we want to minimize number of bins).
        # return num_bins


if __name__ == '__main__':
    import numpy as np


    def priority(item: float, bins: np.ndarray) -> np.ndarray:
        """Returns priority with which we want to add item to each bin.
        Args:
            item: Size of item to be added to the bin.
            bins: Array of capacities for each bin.
        Return:
            Array of same size as bins with priority score of each bin.
        """
        remaining = bins - item

        # Initialize priorities with very low value (will be overwritten for valid bins)
        priorities = np.full_like(bins, -np.inf)

        # Find bins that can fit the item (remaining capacity >= 0)
        valid_bins = remaining >= 0

        if np.any(valid_bins):
            # For bins that can fit the item:
            # 1. Highest priority to bins that would be exactly filled (remaining = 0)
            # 2. Next priority to bins with smallest remaining capacity (best fit)
            priorities[valid_bins] = -remaining[valid_bins]  # Negative so smaller remaining = higher priority

            # Give extra bonus to exact fits to ensure they get highest priority
            exact_fits = remaining == 0
            priorities[exact_fits] = np.inf  # Highest possible priority

        return priorities


    obp = OBPSEvaluation()
    ave_bins = obp.evaluate_program('_', priority)
    print(ave_bins)
