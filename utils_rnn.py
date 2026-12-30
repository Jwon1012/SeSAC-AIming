import matplotlib.pyplot as plt
from tensorflow.keras.datasets import imdb
import numpy as np

INDEX_FROM = 3  # IMDB 데이터의 단어 번호는 get_word_index()보다 3 크다 (0 패딩, 1 시작, 2 모르는 단어)

def plot_learning_curves(history, title):
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.title(title)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()

def decode_imdb(sentence):
  word_to_idx = imdb.get_word_index()
  idx_to_word = dict([(value + INDEX_FROM, key) for (key, value) in word_to_idx.items()])
  idx_to_word.update({0: '<PAD>', 1: '<START>', 2: '<UNK>'})

  decoded_review = ' '.join([idx_to_word.get(i, '<UNK>') for i in sentence])
  return decoded_review

def sentence_to_vector(test_sentence, max_features=10000):
  word_to_idx = imdb.get_word_index()
  encode_test_sentence = [1]  # <START>
  for word in test_sentence.lower().split(' '):
    idx = word_to_idx.get(word, max_features) + INDEX_FROM
    encode_test_sentence.append(idx if idx < max_features else 2)
  print(encode_test_sentence)
  encode_test_sentence = np.array(encode_test_sentence)

  encode_test_sentence = np.reshape(encode_test_sentence, (1, -1))
  return encode_test_sentence
