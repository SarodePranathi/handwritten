from htr.model import load_vocab
vocab = load_vocab('htr_model')
idx = 52
print('vocab size:', len(vocab))
print('index', idx, '->', repr(vocab[idx]) if idx < len(vocab) else 'OUT_OF_RANGE')
