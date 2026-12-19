"""包能导入，且导入时带上 Pascal 兼容设置。"""


def test_package_imports():
    import g1_mimic
    from g1_mimic import warp_compat

    assert g1_mimic.__name__ == "g1_mimic"
    assert warp_compat.PASCAL_MAX_CAPABILITY == (7, 4)
