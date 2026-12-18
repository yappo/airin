#pragma once
#include "CPU/Host.h"
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif

bool configureWorkerWait(bool enable);
void configureWorkerClaims(bool enabled);
long long reclaimedPartitions(void);
int selectBest(const float *x, int n);

typedef void (*ApproveFn)(void *);
void hintAhead(const int *prediction, void *context, ApproveFn ready);

typedef int (*TakeRows)(void *, const void *, const void *, const void *, int, int);
typedef void (*JoinRows)(void *, void *, int, int);
void shareHead(void *context, TakeRows start, JoinRows finish);
void prepareDraftSearch(int scanAll);
void setBoundarySearch(int mode);
int secondProposal(void);
double secondStrength(void);
int proposeWinner(void);
double proposeStrength(void);
int recentRows(const float *scores, int *ids);

int openBytes(void);
int measureBytes(long long *fields);
void closeBytes(void);

#ifdef __cplusplus
}
#endif
