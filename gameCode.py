```python
def longest_palindrome(s: str) -> str:
    """
    使用中心扩展法查找最长回文子串。
    时间复杂度 O(n^2)，空间复杂度 O(1)。

    参数:
        s: 输入字符串，仅由数字和英文字母组成，长度 1 <= len(s) <= 1000

    返回:
        最长回文子串。若存在多个，返回任意一个。
        若输入为空字符串，返回空字符串。
    """
    if not s or len(s) < 1:
        return ""

    start = 0
    end = 0

    def expand_around_center(left: int, right: int) -> int:
        """从中心向两边扩展，返回回文串的长度"""
        while left >= 0 and right < len(s) and s[left] == s[right]:
            left -= 1
            right += 1
        return right - left - 1

    for i in range(len(s)):
        # 奇数长度回文中心（单字符中心）
        len1 = expand_around_center(i, i)
        # 偶数长度回文中心（双字符中心）
        len2 = expand_around_center(i, i + 1)
        max_len = max(len1, len2)

        if max_len > end - start:
            start = i - (max_len - 1) // 2
            end = i + max_len // 2

    return s[start:end + 1]


# ===== 测试 =====
if __name__ == "__main__":
    test_cases = [
        ("babad", {"bab", "aba"}),
        ("cbbd", {"bb"}),
        ("a", {"a"}),
        ("ac", {"a", "c"}),
        ("racecar", {"racecar"}),
        ("", {""}),
    ]

    for s, expected_set in test_cases:
        result = longest_palindrome(s)
        assert result in expected_set, f"FAIL: s={s!r}, got={result!r}, expected in {expected_set}"
        print(f"OK: s={s!r:10} => {result!r}")

    print("\n所有测试通过！")
```