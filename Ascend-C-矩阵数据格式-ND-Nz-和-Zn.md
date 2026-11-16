# Ascend C 矩阵数据格式 ND Nz 和 Zn

矩阵的逻辑形状说明它有多少行、多少列，数据格式决定每个坐标落在内存的哪个位置。Ascend C 中，ND 常用于按行读写，Nz 和 Zn 把矩阵切成分形块以配合 Cube 搬运与计算。读代码时，先确认**块之间的顺序**，再确认**块内元素的顺序**。

## 三种布局和代码命名

| CANN 记法                      | CATLASS 类型 | 块之间 | 块内部       |
| ------------------------------ | ------------ | ------ | ------------ |
| ND（本文取连续行主序）         | `RowMajor`   | 无分块 | 最后一维连续 |
| Nz（常见 API 名 `FRACTAL_NZ`） | `zN`         | 列优先 | 行优先       |
| Zn（常见 API 名 `FRACTAL_ZN`） | `nZ`         | 行优先 | 列优先       |

CANN 的混合大小写记法把块间顺序写在前面。大写 `N` 代表块间列优先，大写 `Z` 代表块间行优先。CATLASS 的标签把块内顺序写在前面，因此 `Nz ↔ zN`、`Zn ↔ nZ`。读源码时，可以直接对照 `MakeLayout` 和 `GetOffset`。 [CANN 分形格式](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/API/ascendcopapi/docs/api/SIMD-API/cube_compute_ISASI/%E7%9F%A9%E9%98%B5%E8%AE%A1%E7%AE%97%E5%88%86%E5%BD%A2%E4%BB%8B%E7%BB%8D/%E5%85%B3%E9%94%AE%E5%88%86%E5%BD%A2%E6%A0%BC%E5%BC%8F%E8%AF%A6%E8%A7%A3.md) · [CATLASS LayoutTag](https://catlass.readthedocs.io/zh-cn/latest/2_Design/02_tla/02_layout_tag/)

## 同一个矩阵的内存顺序

将一个 4×6 矩阵切成 2×2 的教学分形。`B10` 表示第 1 行块、第 0 列块，行列都从 0 开始。

```text
          B00     B01     B02
        0   1 │ 2   3 │ 4   5
        6   7 │ 8   9 │10  11
        ──────┼───────┼──────
       12  13 │14  15 │16  17
       18  19 │20  21 │22  23
          B10     B11     B12
```

| 格式 | 块遍历顺序                        | B00 在内存里的值                       |
| ---- | --------------------------------- | -------------------------------------- |
| ND   | 按原矩阵逐行                      | B00 的两行分开，中间有同一行的其他元素 |
| Nz   | B00 → B10 → B01 → B11 → B02 → B12 | `0, 1, 6, 7`                           |
| Zn   | B00 → B01 → B02 → B10 → B11 → B12 | `0, 6, 1, 7`                           |

下方从左到右为元素地址递增的顺序。竖线在 ND 中分隔原矩阵的行，在 Nz 和 Zn 中分隔分形块。

```text
ND     0  1  2  3  4  5 |  6  7  8  9 10 11 | 12 13 14 15 16 17 | 18 19 20 21 22 23
Nz     0  1  6  7 | 12 13 18 19 |  2  3  8  9 | 14 15 20 21 |  4  5 10 11 | 16 17 22 23
Zn     0  6  1  7 |  2  8  3  9 |  4 10  5 11 | 12 18 13 19 | 14 20 15 21 | 16 22 17 23
```

例如逻辑坐标 `X[2,3]` 的值为 **15**。它在 ND、Nz、Zn 中的元素偏移分别是 **15、13、18**。布局转换保留这个坐标的值，数学转置则将该值放到 `Xᵀ[3,2]`。

## 从逻辑坐标计算地址

令 `r,c` 为行列坐标，`M,N` 为逻辑行列数。设每个分形有 `Br` 行、`Bc` 列，`Mb,Nb` 是向上取整后的分形行数和列数。以下公式适用于分形块紧密排列的完整矩阵。带自定义 stride 的局部视图沿用实际底层步长。

```text
Mb = ceil_div(M, Br)        Nb = ceil_div(N, Bc)
rb = r // Br               cb = c // Bc
ri = r % Br                ci = c % Bc
F  = Br × Bc

offset_ND = r × ld + c                         # 连续 ND 的 ld = N
offset_Nz = (cb × Mb + rb) × F + ri × Bc + ci
offset_Zn = (rb × Nb + cb) × F + ci × Br + ri

byte_address = base + element_offset × sizeof(dtype)
```

将连续内存解释为四维行主序数组时，Nz 的物理维度顺序是 `[Nb, Mb, Br, Bc]`，Zn 是 `[Mb, Nb, Bc, Br]`。若输入是批量矩阵，可在各自的矩阵基址上应用同一公式。

### 分形尺寸与尾块

分形尺寸取决于数据类型和存储位置。以常见的 32 B C0、每分形 16 个 C0 的布局为例，Nz 取 `Br=16, Bc=32 B / sizeof(dtype)`，Zn 将这两个维度交换。BF16 或 FP16 都得到 16×16。INT8 的 Nz 为 16×32、Zn 为 32×16。常规矩阵乘的 L0C Nz 使用 16×16 分形，因此计算 L0C 和 L1 之间的步长时要分别代入各自的块尺寸。 [CANN 分形尺寸与存储位置](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/API/ascendcopapi/docs/api/SIMD-API/cube_compute_ISASI/%E7%9F%A9%E9%98%B5%E8%AE%A1%E7%AE%97%E5%88%86%E5%BD%A2%E4%BB%8B%E7%BB%8D/%E5%85%B3%E9%94%AE%E5%88%86%E5%BD%A2%E6%A0%BC%E5%BC%8F%E8%AF%A6%E8%A7%A3.md) · [CATLASS LayoutTag](https://catlass.readthedocs.io/zh-cn/latest/2_Design/02_tla/02_layout_tag/)

例如 17×33 的 BF16 矩阵按 16×16 分形排布后，物理容量按 32×48 个元素分配，共 3,072 B。逻辑有效域仍是 17×33。若尾部进入 GEMM 的归约范围，按搬运与计算接口的约定将参与乘加的无效数据补零。写回有效结果时使用逻辑行列数。

## 在 Ascend C 搬运中识别布局

对 `C[M,N] = A[M,K] @ B[K,N]`，Cube 从 L0A 和 L0B 读取操作数，在 L0C 保存累加结果。Ascend 950PR/950DT 的常规组合为 **Nz × Zn → Nz**。Atlas A2/A3 的常规组合为 **Zz × Zn → Nz**，其中 Zz 的块间和块内都按行优先。为 GM、UB、L1、L0 的每一段搬运分别记录实际 layout 和 stride。 [CANN 产品格式组合](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/API/ascendcopapi/docs/api/SIMD-API/cube_compute_ISASI/%E7%9F%A9%E9%98%B5%E8%AE%A1%E7%AE%97%E5%88%86%E5%BD%A2%E4%BB%8B%E7%BB%8D/%E5%85%B3%E9%94%AE%E5%88%86%E5%BD%A2%E6%A0%BC%E5%BC%8F%E8%AF%A6%E8%A7%A3.md) · [Mmad 接口](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/atlasascendc_api_07_0249.html)

### 为什么需要 Nz 和 Zn

从连续行主序 ND 矩阵里取一个与分形边界对齐的 **16×16 块**。如果矩阵行宽 `N > 16`，块内每行的 16 个元素连续，但相邻两段的起点相差 `N` 个元素，中间隔着 `N − 16` 个块外元素。整个块因此分散在 **16 段地址**上。

Nz 和 Zn 将块内的 **256 个元素排到同一段连续地址**，这样 Cube 的搬运指令可以按分形取数，省去逐行跨步。以 Ascend 950PR/950DT 为例，一个 16×16 BF16 分形是 512 B，正好是 `Load2DV2` 的基本搬运单位。 [CANN Load2DV2](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/Load2DV2.md)

两种格式的区别在块内取数方向。Nz 让左矩阵的一行沿 `K` 连续，Zn 让右矩阵的一列沿 `K` 连续。 [CANN 关键分形格式](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/API/ascendcopapi/docs/api/SIMD-API/%E5%9F%BA%E7%A1%80API/cube_compute_ISASI/%E7%9F%A9%E9%98%B5%E8%AE%A1%E7%AE%97%E5%88%86%E5%BD%A2%E4%BB%8B%E7%BB%8D/%E5%85%B3%E9%94%AE%E5%88%86%E5%BD%A2%E6%A0%BC%E5%BC%8F%E8%AF%A6%E8%A7%A3.md)