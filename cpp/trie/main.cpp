#include "trie.h"

#include <fstream>
#include <iostream>

int main() {
  std::ifstream file("dict.txt");
  if (!file) {
    std::cerr << "Error opening dictionary file" << std::endl;
    return 1;
  }

  // Read the contents of the dictionary and add them to the trie
  Trie trie;
  std::string word;
  while (std::getline(file, word)) {
    trie.addWord(word);
  }

  std::vector<std::string> testWords = {"helmet",   "internal", "domestic",
                                        "success",  "evidence", "destructive",
                                        "uncommon", "keyboard", "fresh-water"};

  for (auto &testWord : testWords) {
    for (int len = 1; len < testWord.length(); ++len) {
      std::string subStr = testWord.substr(0, len);
      std::string autoCompleteResult;
      if (trie.autoComplete(autoCompleteResult, subStr)) {
        std::cout << subStr;
        for (int j = len; j < testWord.length(); ++j) {
          std::cout << " ";
        }
        std::cout << " auto-completes to: " << autoCompleteResult << std::endl;
      } else {
        std::cout << subStr << " has no auto-completion" << std::endl;
      }
    }
  }

  std::cout << std::endl;

  for (int i = 1; i < 6; ++i) {
    std::string mostCommonPrefix;
    trie.mostCommonPrefix(mostCommonPrefix, i);
    std::cout << "Most common prefix of length " << i << ": "
              << mostCommonPrefix << std::endl;
  }

  file.close();
  return 0;
}
