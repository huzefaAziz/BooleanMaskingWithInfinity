import numpy as np
import operator
import pandas as pd

# Method 1: Enhanced InfinityComparison with boolean indexing
class InfinityComparison:
    def __init__(self, inf_value, comparison_values, op):
        self.inf_value = inf_value
        self.comparison_values = np.array(comparison_values)
        self.op = op
        # Create boolean mask for each comparison
        self.boolean_mask = op(inf_value, self.comparison_values)
    
    def get_original_values(self):
        return self.comparison_values
    
    def get_boolean_mask(self):
        return self.boolean_mask
    
    def filter_by_mask(self, data):
        """Filter data using the boolean mask"""
        return np.array(data)[self.boolean_mask]
    
    def get_masked_originals(self):
        """Get only the original values where comparison is True"""
        return self.comparison_values[self.boolean_mask]

# Example usage with arrays
data = np.array([1, 5, 10, -3, 0, 100, 7])
labels = ['a', 'b', 'c', 'd', 'e', 'f', 'g']

# Compare infinity with each value using >= operator
comp = InfinityComparison(np.inf, data, operator.ge)
print("Method 1: InfinityComparison with Boolean Indexing")
print(f"Original values: {comp.get_original_values()}")
print(f"Boolean mask (∞ >= values): {comp.get_boolean_mask()}")
print(f"Filtered labels: {comp.filter_by_mask(labels)}")
print(f"Values where ∞ >= value is True: {comp.get_masked_originals()}")

print("\n" + "="*60 + "\n")

# Method 2: TrackedInfinity with boolean indexing support
class TrackedInfinity:
    def __init__(self):
        self.value = np.inf
        self.last_comparison_values = None
        self.last_operation = None
        self.last_boolean_mask = None
    
    def compare_array(self, other_array, operation='>='):
        """Compare with array and return boolean mask"""
        self.last_comparison_values = np.array(other_array)
        self.last_operation = operation
        
        if operation == '>=':
            self.last_boolean_mask = self.value >= self.last_comparison_values
        elif operation == '<=':
            self.last_boolean_mask = self.value <= self.last_comparison_values
        elif operation == '>':
            self.last_boolean_mask = self.value > self.last_comparison_values
        elif operation == '<':
            self.last_boolean_mask = self.value < self.last_comparison_values
        elif operation == '==':
            self.last_boolean_mask = self.value == self.last_comparison_values
        
        return self.last_boolean_mask
    
    def get_last_mask(self):
        return self.last_boolean_mask
    
    def filter_data(self, data):
        """Filter any data using the last computed boolean mask"""
        if self.last_boolean_mask is not None:
            return np.array(data)[self.last_boolean_mask]
        return None
    
    def get_true_values(self):
        """Get original comparison values where mask is True"""
        if self.last_boolean_mask is not None and self.last_comparison_values is not None:
            return self.last_comparison_values[self.last_boolean_mask]
        return None

# Example usage
tracked_inf = TrackedInfinity()
test_values = np.array([2, -5, 15, 0, 8, -10])
colors = ['red', 'blue', 'green', 'yellow', 'purple', 'orange']

mask = tracked_inf.compare_array(test_values, '>=')
print("Method 2: TrackedInfinity with Array Comparison")
print(f"Test values: {test_values}")
print(f"Boolean mask (∞ >= values): {mask}")
print(f"Filtered colors: {tracked_inf.filter_data(colors)}")
print(f"Values where condition is True: {tracked_inf.get_true_values()}")

print("\n" + "="*60 + "\n")

# Method 3: Context manager with boolean indexing
class InfinityContext:
    def __init__(self):
        self.comparisons = []
        self.current_mask = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        pass
    
    def compare_array(self, inf_val, other_array, operation='>='):
        """Compare infinity with array and create boolean mask"""
        other_array = np.array(other_array)
        
        if operation == '>=':
            mask = inf_val >= other_array
        elif operation == '<=':
            mask = inf_val <= other_array
        elif operation == '>':
            mask = inf_val > other_array
        elif operation == '<':
            mask = inf_val < other_array
        elif operation == '==':
            mask = inf_val == other_array
        else:
            raise ValueError(f"Unsupported operation: {operation}")
        
        comparison_data = {
            'inf_value': inf_val,
            'comparison_values': other_array,
            'operation': operation,
            'boolean_mask': mask,
            'true_indices': np.where(mask)[0],
            'true_values': other_array[mask]
        }
        
        self.comparisons.append(comparison_data)
        self.current_mask = mask
        
        return mask
    
    def apply_mask(self, data, mask_index=-1):
        """Apply a specific mask to data (default: last mask)"""
        if self.comparisons:
            mask = self.comparisons[mask_index]['boolean_mask']
            return np.array(data)[mask]
        return None
    
    def get_indices_where_true(self, mask_index=-1):
        """Get indices where the mask is True"""
        if self.comparisons:
            return self.comparisons[mask_index]['true_indices']
        return None

# Usage with context manager
with InfinityContext() as ctx:
    numbers = np.array([3, -2, 12, 0, 7, -8, 15])
    names = ['Alice', 'Bob', 'Charlie', 'David', 'Eve', 'Frank', 'Grace']
    
    # Create boolean mask
    mask = ctx.compare_array(np.inf, numbers, '>=')
    
    print("Method 3: Context Manager with Boolean Indexing")
    print(f"Original numbers: {numbers}")
    print(f"Boolean mask: {mask}")
    print(f"Filtered names: {ctx.apply_mask(names)}")
    print(f"Indices where True: {ctx.get_indices_where_true()}")

print("\n" + "="*60 + "\n")

# Method 4: Advanced boolean indexing with multiple conditions
def create_infinity_mask_generator():
    """Generator function for creating multiple boolean masks"""
    def mask_generator(values, operations=['>=', '>', '<=', '<', '==']):
        masks = {}
        values = np.array(values)
        
        for op in operations:
            if op == '>=':
                masks[op] = np.inf >= values
            elif op == '<=':
                masks[op] = np.inf <= values
            elif op == '>':
                masks[op] = np.inf > values
            elif op == '<':
                masks[op] = np.inf < values
            elif op == '==':
                masks[op] = np.inf == values
        
        return {
            'original_values': values,
            'masks': masks,
            'filter_data': lambda data, operation: np.array(data)[masks[operation]]
        }
    
    return mask_generator

# Usage of advanced boolean indexing
mask_gen = create_infinity_mask_generator()
sample_data = [4, -1, 9, 0, 6, -3]
sample_labels = ['A', 'B', 'C', 'D', 'E', 'F']

result = mask_gen(sample_data, ['>=', '>', '=='])

print("Method 4: Multiple Boolean Masks")
print(f"Original values: {result['original_values']}")
for op, mask in result['masks'].items():
    print(f"Mask for ∞ {op} values: {mask}")
    filtered_labels = result['filter_data'](sample_labels, op)
    print(f"Filtered labels for '{op}': {filtered_labels}")
    print()

print("="*60 + "\n")

# Method 5: Using with Pandas DataFrame
def infinity_dataframe_filter(df, column, operation='>='):
    """Filter DataFrame rows based on infinity comparison with a column"""
    if operation == '>=':
        mask = np.inf >= df[column]
    elif operation == '<=':
        mask = np.inf <= df[column]
    elif operation == '>':
        mask = np.inf > df[column]
    elif operation == '<':
        mask = np.inf < df[column]
    elif operation == '==':
        mask = np.inf == df[column]
    else:
        raise ValueError(f"Unsupported operation: {operation}")
    
    return {
        'original_dataframe': df,
        'boolean_mask': mask,
        'filtered_dataframe': df[mask],
        'filtered_values': df[column][mask].values,
        'filtered_indices': df[mask].index.tolist()
    }

# Create sample DataFrame
df = pd.DataFrame({
    'values': [5, -2, 10, 0, 8, -5, 12],
    'names': ['John', 'Jane', 'Bob', 'Alice', 'Charlie', 'Diana', 'Eve'],
    'categories': ['A', 'B', 'A', 'C', 'B', 'C', 'A']
})

print("Method 5: DataFrame Boolean Indexing")
print("Original DataFrame:")
print(df)
print()

# Apply infinity comparison filter
filter_result = infinity_dataframe_filter(df, 'values', '>=')
print("Boolean mask (∞ >= values):")
print(filter_result['boolean_mask'].values)
print()
print("Filtered DataFrame:")
print(filter_result['filtered_dataframe'])
print()
print(f"Filtered values: {filter_result['filtered_values']}")
print(f"Filtered indices: {filter_result['filtered_indices']}")

print("\n" + "="*60 + "\n")

# Method 6: Chained boolean operations with infinity
class ChainedInfinityMask:
    def __init__(self, values):
        self.values = np.array(values)
        self.current_mask = np.ones(len(values), dtype=bool)  # Start with all True
        self.operations_history = []
    
    def inf_greater_equal(self, threshold=None):
        """Add condition: infinity >= values (or >= threshold)"""
        if threshold is None:
            new_mask = np.inf >= self.values
        else:
            new_mask = np.inf >= threshold
        self.current_mask = self.current_mask & new_mask
        self.operations_history.append(f"∞ >= {threshold if threshold else 'values'}")
        return self
    
    def inf_less_equal(self, threshold=None):
        """Add condition: infinity <= values (or <= threshold)"""
        if threshold is None:
            new_mask = np.inf <= self.values
        else:
            new_mask = np.inf <= threshold
        self.current_mask = self.current_mask & new_mask
        self.operations_history.append(f"∞ <= {threshold if threshold else 'values'}")
        return self
    
    def value_greater_than(self, threshold):
        """Add condition: values > threshold"""
        new_mask = self.values > threshold
        self.current_mask = self.current_mask & new_mask
        self.operations_history.append(f"values > {threshold}")
        return self
    
    def get_mask(self):
        return self.current_mask
    
    def apply_to_data(self, data):
        return np.array(data)[self.current_mask]
    
    def get_filtered_values(self):
        return self.values[self.current_mask]
    
    def get_operations_history(self):
        return self.operations_history

# Example of chained operations
test_values = np.array([1, 5, -3, 10, 0, 8, -1, 15])
test_items = ['item1', 'item2', 'item3', 'item4', 'item5', 'item6', 'item7', 'item8']

print("Method 6: Chained Boolean Operations")
print(f"Original values: {test_values}")
print(f"Original items: {test_items}")

# Chain multiple conditions
chain = ChainedInfinityMask(test_values)
final_mask = (chain
              .inf_greater_equal()  # ∞ >= values (always True for finite values)
              .value_greater_than(0)  # values > 0
              .get_mask())

print(f"Operations applied: {chain.get_operations_history()}")
print(f"Final boolean mask: {final_mask}")
print(f"Filtered items: {chain.apply_to_data(test_items)}")
print(f"Filtered values: {chain.get_filtered_values()}")