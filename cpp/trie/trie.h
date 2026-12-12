#pragma once

#include <memory>
#include <string>
#include <vector>

class Trie {
public:
  Trie();

  /**
   * @brief Adds a word to the trie.
   *
   * @param word The word to add.
   * @param index Index in the word to start adding from. This is used for
   * recursion, but defaults to 0. The user should not need to set this.
   */
  void addWord(const std::string &word, int index = 0);

  /** @brief Auto-completes a prefix and returns the first matching word.
   *
   * @param result The string to store the auto-completed word.
   * @param prefix The prefix to auto-complete.
   * @param index Index in the prefix to start auto-completing from. This is
   * used for recursion, but defaults to 0. The user should not need to set
   * this.
   * @return true if a word was auto-completed, false otherwise.
   */
  bool autoComplete(std::string &result, const std::string &prefix,
                    int index = 0) const;

  /**
   * @brief Find the most common prefix of a certain length in the trie.
   *
   * @param result The string to store the most common prefix.
   * @param length The length of the prefix to find. This is set by the user,
   * but is decreased during recursion.
   * @return The number of occurrences of the most common prefix.
   */
  int mostCommonPrefix(std::string &result, int length) const;

private:
  int getIndex(char c) const;
  char getChar(int index) const;

  std::vector<std::unique_ptr<Trie>> children_;
  bool isEndOfWord_; // Indicates if the current node is the end of a word
};
