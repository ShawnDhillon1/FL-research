# flower_tutorial/vdb.py
import numpy as np
# take clients updates and turn them into smaller feature vector
def embed_update(delta_arrays, train_loss=None, eval_loss=None, eval_acc=None):
    """
    delta_arrays: list[np.ndarray] representing Δ for each parameter tensor.
    Return a compact feature vector v_i.
    """
    # global norm + top-K layer norms 
    norms = [] # emoty list 
    total_sq = 0.0
    for arr in delta_arrays:
        a = arr.ravel().astype(np.float32) # takes update, flattens it into one dimension & converts to 32 bit
        total_sq += float(np.dot(a, a))#computes dot product of a & adds to total_sq
        norms.append(np.sqrt(float(np.dot(a, a))))# takes sqr root after computing a*a
    global_norm = np.sqrt(total_sq)#L2 norm of clients dull updates across tensors

    v = [global_norm]
    # creates new list of tensro norms sorted largest to smallest
    norms_sorted = sorted(norms, reverse=True)
    v.extend(norms_sorted[:10])  #  10 tensor norms
    # if provided convert to float and add to feature vector
    if train_loss is not None: v.append(float(train_loss))
    if eval_loss is not None:  v.append(float(eval_loss))
    if eval_acc is not None:   v.append(float(eval_acc))
    # converts list v into numpy array of type float 32
    return np.array(v, dtype=np.float32)
# compute center of a group of client vectors, uses mediam which is more robust 
def robust_center(vectors):
    """
    Coordinate-wise median center c^t.
    vectors: list[np.ndarray] all same dimension
    """
    # takes vectors and stacks them into 2D array
    V = np.stack(vectors, axis=0)
    #computes median 
    return np.median(V, axis=0).astype(np.float32)
# computes how far one vector is from center vector
def score_distance(v, c):
    """L2 distance score_i = ||v - c||_2"""
    d = v - c
    # commputes dot product of d with itself then sqr root, gives anamoly score
    return float(np.sqrt(np.dot(d, d)))
