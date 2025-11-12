import math

from DecisonTree import Leaf, Question, DecisionNode, class_counts
from utils import *

"""
Make the imports of python packages needed
"""


class ID3:
    def __init__(self, label_names: list, min_for_pruning=0, target_attribute='diagnosis'):
        self.label_names = label_names
        self.target_attribute = target_attribute
        self.tree_root = None
        self.used_features = set()
        self.min_for_pruning = min_for_pruning

    @staticmethod
    def entropy(rows: np.ndarray, labels: np.ndarray):
        """
        Calculate the entropy of a distribution for the classes probability values.
        :param rows: array of samples
        :param labels: rows data labels.
        :return: entropy value.
        """
        #  Calculate the entropy of the data as shown in the class.
        #  - You can use counts as a helper dictionary of label -> count, or implement something else.

        
        # calcute the class counts
        counts = np.array(list(class_counts(rows, labels).values()))
        
        # calculate the entropy using the counts
        probs = counts / counts.sum()
        
        # calculate the entropy
        _entropy = -np.sum(probs * np.log2(probs, where=(probs > 0)))
        # ========================

        return _entropy

    def info_gain(self, left, left_labels, right, right_labels, current_info_gain=None):
        """
        Calculate the information gain, as the current_info_gain of the starting node, minus the weighted entropy of
        two child nodes.
        :param left: the left child rows.
        :param left_labels: the left child labels.
        :param right: the right child rows.
        :param right_labels: the right child labels.
        :param current_info_gain: the current info_gain of the current node
        :return: the info gain for splitting the current node into the two children left and right.
        """
        #  - Calculate the entropy of the data of the left and the right child.
        #  - Calculate the info gain as shown in class.
        assert (len(left) == len(left_labels)) and (len(right) == len(right_labels)), \
            'The split of current node is not right, rows size should be equal to labels size.'
            
        info_gain_value = 0.0
        # ====== YOUR CODE: ======
        
        # calculate the current information gain if not provided
        if current_info_gain is None:
            current_info_gain = self.entropy(np.concatenate((left, right)), np.concatenate((left_labels, right_labels)))

        total_left = len(left)
        total_right = len(right)
        total = total_left + total_right

        if total == 0:
            return 0.0
        
        weighted_entropy = (
            (total_left * self.entropy(left, left_labels) +
            total_right * self.entropy(right, right_labels)) / total
        )

        info_gain_value = current_info_gain - weighted_entropy
        # ========================

        return info_gain_value

    def partition(self, rows, labels, question: Question, current_uncertainty):
        """
        Partitions the rows by the question.
        :param rows: array of samples
        :param labels: rows data labels.
        :param question: an instance of the Question which we will use to partition the data.
        :param current_uncertainty: the current uncertainty of the current node
        :return: Tuple of (gain, true_rows, true_labels, false_rows, false_labels)
        """
        #   - For each row in the dataset, check if it matches the question.
        #   - If so, add it to 'true rows', otherwise, add it to 'false rows'.
        #   - Calculate the info gain using the `info_gain` method.

        assert len(rows) == len(labels), 'Rows size should be equal to labels size.'

        # ====== YOUR CODE: ======
        rows = np.asarray(rows)
        labels = np.asarray(labels)

        # Check if the question matches each row
        mask = np.array([question.match(row) for row in rows])

        # partition the rows and labels based on the question
        true_rows = rows[mask]
        true_labels = labels[mask]
        false_rows = rows[~mask]
        false_labels = labels[~mask]

        # computing information gain
        gain = self.info_gain(true_rows, true_labels, false_rows, false_labels, current_uncertainty)      
        # ========================

        return gain, true_rows, true_labels, false_rows, false_labels

    def find_best_split(self, rows, labels):
        """
        Find the best question to ask by iterating over every feature / value and calculating the information gain.
        :param rows: array of samples
        :param labels: rows data labels.
        :return: Tuple of (best_gain, best_question, best_true_rows, best_true_labels, best_false_rows, best_false_labels)
        """
        #   - For each feature of the dataset, build a proper question to partition the dataset using this feature.
        #   - find the best feature to split the data. (using the `partition` method)
       
        # keep track of the best information gain
        best_gain = - math.inf 
        current_uncertainty = self.entropy(rows, labels)
        
        # ====== YOUR CODE: ======
        n_features = rows.shape[1]
        
        # iterate over each feature
        for col_idx in range(n_features):
            column = rows[:, col_idx]
            
            # get unique values in the column
            unique_values = np.unique(column)
        
            # iterate over each unique value
            for value in unique_values:
                question = Question(column, col_idx, value) 
                gain, true_rows, true_labels, false_rows, false_labels = self.partition(rows, labels, question, current_uncertainty)
                
                # Check if this question is better than the best one found so far
                if gain > best_gain or (gain == best_gain and col_idx > best_question.column_idx):
                    best_gain = gain
                    best_question = question
                    best_true_rows = true_rows
                    best_true_labels = true_labels
                    best_false_rows = false_rows
                    best_false_labels = false_labels
                    
        # ========================

        return best_gain, best_question, best_true_rows, best_true_labels, best_false_rows, best_false_labels

    def build_tree(self, rows, labels):
        """
        Build the decision Tree in recursion.
        :param rows: array of samples
        :param labels: rows data labels.
        :return: a Question node, This records the best feature / value to ask at this point, depending on the answer.
                or leaf if we have to prune this branch (in which cases ?)

        """
        #   - Try partitioning the dataset using the feature that produces the highest gain.
        #   - Recursively build the true, false branches.
        #   - Build the Question node which contains the best question with true_branch, false_branch as children
        
        # ====== YOUR CODE: ======
        best_gain, best_question, true_rows, true_labels, false_rows, false_labels = self.find_best_split(rows, labels)
        
        if best_gain == 0 or len(rows) <= self.min_for_pruning:
            # if there is no gain, we create a leaf node with the class counts
            # also a leaf node is created when we cannot split further or when we reach the minimum number of samples for pruning
            return Leaf(rows, labels)
        
        # recursively build the true and false branches
        true_branch = self.build_tree(true_rows, true_labels)
        false_branch = self.build_tree(false_rows, false_labels)
        # ========================

        return DecisionNode(best_question, true_branch, false_branch)

    def fit(self, x_train, y_train):
        """
        Trains the ID3 model. By building the tree.
        :param x_train: A labeled training data.
        :param y_train: training data labels.
        """
        # Build the tree that fits the input data and save the root to self.tree_root

        # ====== YOUR CODE: ======
        assert len(x_train) == len(y_train)
        
        # build the decision tree from the training data
        self.tree_root = self.build_tree(np.array(x_train), np.array(y_train))
        # ========================

    def predict_sample(self, row, node: DecisionNode | Leaf = None):
        """
        Predict the most likely class for single sample in subtree of the given node.
        :param row: vector of shape (1,D).
        :return: The row prediction.
        """
        # Implement ID3 class prediction for set of data.
        #   - Decide whether to follow the true-branch or the false-branch.
        #   - Compare the feature / value stored in the node, to the example we're considering.

        # if node is None, start from the root of the tree.
        if node is None:
            node = self.tree_root
        prediction = None

        # ====== YOUR CODE: ======
        # Check if the node is a leaf node or a decision node and act accordingly
        if isinstance(node, Leaf):
            # return the class with the highest count efficiently
            prediction = max(node.predictions, key=node.predictions.get)
        else:
            # follow the tree based on the question's andwer
            branch = node.true_branch if node.question.match(row) else node.false_branch
            prediction = self.predict_sample(row, branch)
        # ========================

        return prediction

    def predict(self, rows):
        """
        Predict the most likely class for each sample in a given vector.
        :param rows: vector of shape (N,D) where N is the number of samples.
        :return: A vector of shape (N,) containing the predicted classes.
        """
        #  Implement ID3 class prediction for set of data.
        
        # ====== YOUR CODE: ======
        # predict for each row in the input rows
        y_pred = np.array([self.predict_sample(row) for row in rows])
        # ========================

        return y_pred
