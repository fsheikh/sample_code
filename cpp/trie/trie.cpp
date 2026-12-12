#include "trie.h"

Trie::Trie()
    : children_(27 /* a-z and special character for other letters (Replace with '*')*/),
      isEndOfWord_(false) {}

void Trie::addWord(const std::string &word, int index) {
  // TODO 1
  // Get character index, look it up in the childern vector, in case null crete a Trie object
  // otherwise go to next char
  Trie* current = this;
  for (auto c: word) {
    int vectorIndex = Trie::getIndex(c);
    if (current_[vectorIndex].get() != nullptr) {
      current = children_[vectorIndex].get();
      continue;
    } else {
      children_[vectorIndex] = make_unique<Trie>();
      current = children_[vectorIndex];
    }
  }
  current->isEndOfWord_ = true;
}

bool Trie::autoComplete(std::string &result, const std::string &prefix,
                        int index) const {
  // TODO 2
  return false;
}

int Trie::mostCommonPrefix(std::string &result, int length) const {
  // TODO 3
  return 0;
}

// Helper functions to convert characters to indices and vice versa

int Trie::getIndex(char c) const {
  int index = c - 'a';
  if (index >= 0 && index < 26) {
    return index;
  }

  index = c - 'a';
  if (index >= 0 && index < 26) {
    return index;
  }

  return 26;
}

char Trie::getChar(int index) const {
  if (index >= 0 && index < 26) {
    return 'a' + index;
  }
  return '*'; // Special character for other letters
}
