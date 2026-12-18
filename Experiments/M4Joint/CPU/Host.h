#pragma once
#ifdef __cplusplus
extern "C" {
#endif
void startDecode(void);
void bindTensor(const char *key, void *w, void *s, void *b, int rows, int cols, int bits, int group);
void bindState(int i, void *a, void *b);
void decodeCPU(int pos, void *streams, void *logits, int batch);
void finishBatch(int count, int steps);

// A nonzero return interrupts only a trailing CPU group that cannot be committed.
typedef int (*LayerCallback)(void *context, int depth);
void bindUpdates(int layer, void *updates);
void invalidateGPUKeys(int position, int count);
void decodePositions(int pos, void *streams, void *logits, int batch, void *input, void *history,
                     int pending, int offset, void *context, LayerCallback callback);
void draftCPU(int pos, void *embedding, void *hidden, void *keys, void *values, void *ids, int n,
              void *result, void *newHidden);
void observeCPU(int pos, int batch, void *embeddings, void *hidden, void *keys, void *values);
void endTeam(void);
#ifdef __cplusplus
}
#endif
