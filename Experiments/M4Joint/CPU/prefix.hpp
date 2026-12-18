// Assign the first half of large jobs in contiguous ranges. Use dynamic
// scheduling for the rest, preserving the tile boundary of each expert.
struct Prefix {
    int contiguous;
    explicit Prefix(int n, int tile) {
        int count = tile ? (n + tile - 1) / tile : 0;
        contiguous = count >= 3 * workers ? count / 2 : 0;
    }
    template <class F> inline void apply(int k, int n, int tile, F &f) const {
        int first = k * contiguous / workers, last = (k + 1) * contiguous / workers;
        for (int j = first * tile; j < last * tile; j += tile)
            f(j, min(n, j + tile));
        for (int j = cursor.fetch_add(tile, memory_order_relaxed); j < n;
             j = cursor.fetch_add(tile, memory_order_relaxed))
            f(j, min(n, j + tile));
    }
};
