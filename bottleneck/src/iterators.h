// Copyright 2010-2019 Keith Goodman
// Copyright 2019 Bottleneck Developers
#ifndef ITERATORS_H_
#define ITERATORS_H_

#include <string.h>
#include <numpy/arrayobject.h>

/*
   Bottleneck iterators are based on ideas from NumPy's PyArray_IterAllButAxis
   and PyArray_ITER_NEXT.
*/

/* Byte order aware element access ---------------------------------------

   The C kernels below dereference typed pointers directly, which only
   interprets data correctly for the native byte order.  Arrays with a
   non-native byte order (e.g. dtype '>f8' on a little-endian machine) used
   to be routed to the slow Python implementation.  The accessors below
   transparently byte-swap each element when the iterator was initialized
   over a byte-swapped array, so the exact same kernels run at near-native
   speed and produce bit-identical results.  Loads use memcpy so that
   unaligned/strided addresses are safe; stores re-encode the value in the
   array's own byte order, which keeps in-place operations (replace, push,
   partition) working on the original byte-swapped array.
*/

#if defined(__GNUC__) || defined(__clang__)
#define BN_BSWAP16(x) __builtin_bswap16(x)
#define BN_BSWAP32(x) __builtin_bswap32(x)
#define BN_BSWAP64(x) __builtin_bswap64(x)
#else
static inline npy_uint16 BN_BSWAP16(npy_uint16 x)
{
    return (npy_uint16)(((x & 0x00ffU) << 8) | ((x & 0xff00U) >> 8));
}
static inline npy_uint32 BN_BSWAP32(npy_uint32 x)
{
    return ((x & 0x000000ffU) << 24) | ((x & 0x0000ff00U) << 8) |
           ((x & 0x00ff0000U) >> 8) | ((x & 0xff000000U) >> 24);
}
static inline npy_uint64 BN_BSWAP64(npy_uint64 x)
{
    return ((x & 0x00000000000000ffULL) << 56) |
           ((x & 0x000000000000ff00ULL) << 40) |
           ((x & 0x0000000000ff0000ULL) << 24) |
           ((x & 0x00000000ff000000ULL) << 8) |
           ((x & 0x000000ff00000000ULL) >> 8) |
           ((x & 0x0000ff0000000000ULL) >> 24) |
           ((x & 0x00ff000000000000ULL) >> 40) |
           ((x & 0xff00000000000000ULL) >> 56);
}
#endif

#define BN_DEFINE_GETTER(NAME, CTYPE, UTYPE, BSWAP)                          \
static inline CTYPE bn_get_##NAME(const char *p, int swapped)               \
{                                                                           \
    UTYPE bits;                                                             \
    memcpy(&bits, p, sizeof(bits));                                         \
    if (swapped) {                                                          \
        bits = (UTYPE)BSWAP((UTYPE)bits);                                   \
    }                                                                       \
    CTYPE value;                                                            \
    memcpy(&value, &bits, sizeof(value));                                   \
    return value;                                                           \
}

#define BN_DEFINE_SETTER(NAME, CTYPE, UTYPE, BSWAP)                          \
static inline void bn_set_##NAME(char *p, CTYPE value, int swapped)         \
{                                                                           \
    UTYPE bits;                                                             \
    memcpy(&bits, &value, sizeof(bits));                                     \
    if (swapped) {                                                          \
        bits = (UTYPE)BSWAP((UTYPE)bits);                                   \
    }                                                                       \
    memcpy(p, &bits, sizeof(bits));                                          \
}

BN_DEFINE_GETTER(float64, npy_float64, npy_uint64, BN_BSWAP64)
BN_DEFINE_SETTER(float64, npy_float64, npy_uint64, BN_BSWAP64)
BN_DEFINE_GETTER(float32, npy_float32, npy_uint32, BN_BSWAP32)
BN_DEFINE_SETTER(float32, npy_float32, npy_uint32, BN_BSWAP32)
BN_DEFINE_GETTER(int64, npy_int64, npy_uint64, BN_BSWAP64)
BN_DEFINE_SETTER(int64, npy_int64, npy_uint64, BN_BSWAP64)
BN_DEFINE_GETTER(int32, npy_int32, npy_uint32, BN_BSWAP32)
BN_DEFINE_SETTER(int32, npy_int32, npy_uint32, BN_BSWAP32)

/* Read/write an element of the iterator's input array.  The `dtype` token is
 * one of float64, float32, int64, int32 and the iterator is always named
 * `it`. */
#define BN_GET(dtype, ptr)   bn_get_##dtype((const char *)(ptr), it.swap)
#define BN_SET(dtype, ptr, v) bn_set_##dtype((char *)(ptr), (npy_##dtype)(v), it.swap)

/* Write an element of the iter2 output array, honouring the output's own
 * byte order (move kernels may return a byte-swapped dtype matching the
 * input, e.g. >f4 -> >f4). */
#define BN_OSSET(dtype, ptr, v) bn_set_##dtype((char *)(ptr), (npy_##dtype)(v), it.oswap)

/* Statement-form replacement for the old `YI(dtype) = value;` lvalue macro.
 * Stores `value` at the current output index and advances `it.i`, which is
 * also the loop progression used by the move window loops.  Evaluating the
 * value before the increment makes the sequencing explicit (the old macro
 * triggered -Wsequence-point when the RHS read `it.i`). */
#define BN_YI(dtype, value) \
    do { \
        BN_OSSET(dtype, it.py + it.i * it.ystride, (value)); \
        it.i++; \
    } while (0)

/* Allocate a move-window output.  Normally this is a native-byte-order array
 * of `type_num` (identical to PyArray_EMPTY).  When the input is byte-swapped
 * and the output type is the same numeric type as the input (the floating
 * point move kernels, including move_argmin/move_argmax which store indices
 * as floats), preserve the input dtype descriptor (and hence byte order),
 * matching the bottleneck.slow reference which uses np.empty_like.  Integer
 * inputs always produce native float64 outputs and take the PyArray_EMPTY
 * path. */
static inline PyObject *
bn_new_move_output(PyArrayObject *a, int type_num)
{
    if (PyArray_ISBYTESWAPPED(a) && PyArray_TYPE(a) == type_num) {
        PyArray_Descr *d = PyArray_DESCR(a);
        Py_INCREF(d);
        /* PyArray_NewFromDescr steals the descriptor reference. */
        return PyArray_NewFromDescr(&PyArray_Type, d,
                                     PyArray_NDIM(a), PyArray_SHAPE(a),
                                     NULL, NULL, 0, NULL);
    }
    return PyArray_EMPTY(PyArray_NDIM(a), PyArray_SHAPE(a), type_num, 0);
}

/* one input array ------------------------------------------------------- */

/* these iterators are used mainly by reduce functions such as nansum */

struct _iter {
    int        ndim_m2; /* ndim - 2 */
    int        axis;    /* axis to not iterate over */
    Py_ssize_t length;  /* a.shape[axis] */
    Py_ssize_t astride; /* a.strides[axis] */
    npy_intp   stride;  /* element-level stride to take in the array */
    npy_intp   i;       /* integer used by some macros */
    npy_intp   its;     /* number of iterations completed */
    npy_intp   nits;    /* number of iterations iterator plans to make */
    npy_intp   indices[NPY_MAXDIMS];  /* current location of iterator */
    npy_intp   astrides[NPY_MAXDIMS]; /* a.strides, a.strides[axis] removed */
    npy_intp   shape[NPY_MAXDIMS];    /* a.shape, a.shape[axis] removed */
    char       *pa;     /* pointer to data corresponding to indices */
    int        swap;    /* input array uses a non-native byte order */
    PyArrayObject *a_ravel; /* NULL or pointer to ravelled input array */
};
typedef struct _iter iter;

static inline void
init_iter_one(iter *it, PyArrayObject *a, int axis)
{
    int i, j = 0;
    const int ndim = PyArray_NDIM(a);
    const npy_intp *shape = PyArray_SHAPE(a);
    const npy_intp *strides = PyArray_STRIDES(a);
    const npy_intp item_size = PyArray_ITEMSIZE(a);

    it->axis = axis;
    it->its = 0;
    it->nits = 1;
    it->pa = PyArray_BYTES(a);
    it->swap = PyArray_ISBYTESWAPPED(a) ? 1 : 0;

    it->ndim_m2 = -1;
    it->length = 1;
    it->astride = 0;

    if (ndim != 0) {
        it->ndim_m2 = ndim - 2;
        for (i = 0; i < ndim; i++) {
            if (i == axis) {
                it->astride = strides[i];
                it->length = shape[i];
            } else {
                it->indices[j] = 0;
                it->astrides[j] = strides[i];
                it->shape[j] = shape[i];
                it->nits *= shape[i];
                j++;
            }
        }
    }
    it->stride = it->astride / item_size;
}

/*
 * If both ravel != 0 and it.a_ravel != NULL then you are responsible for
 * calling Py_DECREF(it.a_ravel) after you are done with the iterator.
 * See nanargmin for an example.
 */
static inline void
init_iter_all(iter *it, PyArrayObject *a, int ravel, int anyorder)
{
    int i, j = 0;
    const int ndim = PyArray_NDIM(a);
    const npy_intp *shape = PyArray_SHAPE(a);
    const npy_intp *strides = PyArray_STRIDES(a);
    const npy_intp item_size = PyArray_ITEMSIZE(a);

    it->axis = 0;
    it->its = 0;
    it->nits = 1;
    it->a_ravel = NULL;

    /* The fix for relaxed strides checking in numpy and the fix for
     * issue #183 has left this if..else tree in need of a refactor from the
     * the ground up */
    if (ndim == 1) {
        it->ndim_m2 = -1;
        it->length = shape[0];
        it->astride = strides[0];
    } else if (ndim == 0) {
        it->ndim_m2 = -1;
        it->length = 1;
        it->astride = 0;
    } else if (C_CONTIGUOUS(a) && !F_CONTIGUOUS(a)) {
        /* The &&! in the next two else ifs is to deal with relaxed
         * stride checking introduced in numpy 1.12.0; see gh #161 */
        it->ndim_m2 = -1;
        it->axis = ndim - 1;
        it->length = PyArray_SIZE(a);
        it->astride = 0;
        for (i=ndim-1; i > -1; i--) {
            /* skip length-one axes and zero strides; their stride is never
             * traversed and may be arbitrarily large in a transposed view
             * such as np.zeros((1, 500, 2)).transpose(1, 2, 0) */
            if (shape[i] == 1 || strides[i] == 0) {
                continue;
            }
            it->astride = strides[i];
            break;
       }
    } else if (F_CONTIGUOUS(a) && !C_CONTIGUOUS(a)) {
        if (anyorder || !ravel) {
            it->ndim_m2 = -1;
            it->length = PyArray_SIZE(a);
            it->astride = 0;
            for (i=0; i < ndim; i++) {
                /* skip length-one axes and zero strides; their stride is never
                 * traversed and may be arbitrarily large in a transposed view
                 * such as np.zeros((1, 192, 121)).transpose(0, 2, 1) */
                if (shape[i] == 1 || strides[i] == 0) {
                    continue;
                }
                it->astride = strides[i];
                break;
           }
        } else {
            it->ndim_m2 = -1;
            if (anyorder) {
                a = (PyArrayObject *)PyArray_Ravel(a, NPY_ANYORDER);
            } else {
                a = (PyArrayObject *)PyArray_Ravel(a, NPY_CORDER);
            }
            it->a_ravel = a;
            it->length = PyArray_DIM(a, 0);
            it->astride = PyArray_STRIDE(a, 0);
        }
    } else if (ravel) {
        it->ndim_m2 = -1;
        if (anyorder) {
            a = (PyArrayObject *)PyArray_Ravel(a, NPY_ANYORDER);
        } else {
            a = (PyArrayObject *)PyArray_Ravel(a, NPY_CORDER);
        }
        it->a_ravel = a;
        it->length = PyArray_DIM(a, 0);
        it->astride = PyArray_STRIDE(a, 0);
    } else {
        it->ndim_m2 = ndim - 2;
        it->astride = strides[0];
        for (i = 1; i < ndim; i++) {
            if (strides[i] < it->astride) {
                it->astride = strides[i];
                it->axis = i;
            }
        }
        it->length = shape[it->axis];
        for (i = 0; i < ndim; i++) {
            if (i != it->axis) {
                it->indices[j] = 0;
                it->astrides[j] = strides[i];
                it->shape[j] = shape[i];
                it->nits *= shape[i];
                j++;
            }
        }
    }

    it->stride = it->astride / item_size;
    it->pa = PyArray_BYTES(a);
    /* `a` may have been replaced by a ravelled view/copy above; its byte
     * order is the same as the original input. */
    it->swap = PyArray_ISBYTESWAPPED(a) ? 1 : 0;
}

#define NEXT \
    for (it.i = it.ndim_m2; it.i > -1; it.i--) { \
        if (it.indices[it.i] < it.shape[it.i] - 1) { \
            it.pa += it.astrides[it.i]; \
            it.indices[it.i]++; \
            break; \
        } \
        it.pa -= it.indices[it.i] * it.astrides[it.i]; \
        it.indices[it.i] = 0; \
    } \
    it.its++;

/* two input arrays ------------------------------------------------------ */

/* this iterator is used mainly by moving window functions such as move_sum */

struct _iter2 {
    int        ndim_m2;
    int        axis;
    Py_ssize_t length;
    Py_ssize_t astride;
    Py_ssize_t ystride;
    npy_intp   i;
    npy_intp   its;
    npy_intp   nits;
    npy_intp   indices[NPY_MAXDIMS];
    npy_intp   astrides[NPY_MAXDIMS];
    npy_intp   ystrides[NPY_MAXDIMS];
    npy_intp   shape[NPY_MAXDIMS];
    char       *pa;
    char       *py;
    int        swap;   /* input array uses a non-native byte order */
    int        oswap;  /* output array uses a non-native byte order */
};
typedef struct _iter2 iter2;

static inline void
init_iter2(iter2 *it, PyArrayObject *a, PyObject *y, int axis)
{
    int i, j = 0;
    const int ndim = PyArray_NDIM(a);
    const npy_intp *shape = PyArray_SHAPE(a);
    const npy_intp *astrides = PyArray_STRIDES(a);
    const npy_intp *ystrides = PyArray_STRIDES((PyArrayObject *)y);

    /* to avoid compiler warning of uninitialized variables */
    it->length = 0;
    it->astride = 0;
    it->ystride = 0;

    it->ndim_m2 = ndim - 2;
    it->axis = axis;
    it->its = 0;
    it->nits = 1;
    it->pa = PyArray_BYTES(a);
    it->py = PyArray_BYTES((PyArrayObject *)y);
    it->swap = PyArray_ISBYTESWAPPED(a) ? 1 : 0;
    it->oswap = PyArray_ISBYTESWAPPED((PyArrayObject *)y) ? 1 : 0;

    for (i = 0; i < ndim; i++) {
        if (i == axis) {
            it->astride = astrides[i];
            it->ystride = ystrides[i];
            it->length = shape[i];
        } else {
            it->indices[j] = 0;
            it->astrides[j] = astrides[i];
            it->ystrides[j] = ystrides[i];
            it->shape[j] = shape[i];
            it->nits *= shape[i];
            j++;
        }
    }
}

#define NEXT2 \
    for (it.i = it.ndim_m2; it.i > -1; it.i--) { \
        if (it.indices[it.i] < it.shape[it.i] - 1) { \
            it.pa += it.astrides[it.i]; \
            it.py += it.ystrides[it.i]; \
            it.indices[it.i]++; \
            break; \
        } \
        it.pa -= it.indices[it.i] * it.astrides[it.i]; \
        it.py -= it.indices[it.i] * it.ystrides[it.i]; \
        it.indices[it.i] = 0; \
    } \
    it.its++;

/* three input arrays ---------------------------------------------------- */

/* this iterator is used mainly by rankdata and nanrankdata */

struct _iter3 {
    int        ndim_m2;
    int        axis;
    Py_ssize_t length;
    Py_ssize_t astride;
    Py_ssize_t ystride;
    Py_ssize_t zstride;
    npy_intp   i;
    npy_intp   its;
    npy_intp   nits;
    npy_intp   indices[NPY_MAXDIMS];
    npy_intp   astrides[NPY_MAXDIMS];
    npy_intp   ystrides[NPY_MAXDIMS];
    npy_intp   zstrides[NPY_MAXDIMS];
    npy_intp   shape[NPY_MAXDIMS];
    char       *pa;
    char       *py;
    char       *pz;
    int        swap;
};
typedef struct _iter3 iter3;

static inline void
init_iter3(iter3 *it, PyArrayObject *a, PyObject *y, PyObject *z, int axis)
{
    int i, j = 0;
    const int ndim = PyArray_NDIM(a);
    const npy_intp *shape = PyArray_SHAPE(a);
    const npy_intp *astrides = PyArray_STRIDES(a);
    const npy_intp *ystrides = PyArray_STRIDES((PyArrayObject *)y);
    const npy_intp *zstrides = PyArray_STRIDES((PyArrayObject *)z);

    /* to avoid compiler warning of uninitialized variables */
    it->length = 0;
    it->astride = 0;
    it->ystride = 0;
    it->zstride = 0;

    it->ndim_m2 = ndim - 2;
    it->axis = axis;
    it->its = 0;
    it->nits = 1;
    it->pa = PyArray_BYTES(a);
    it->py = PyArray_BYTES((PyArrayObject *)y);
    it->pz = PyArray_BYTES((PyArrayObject *)z);
    it->swap = PyArray_ISBYTESWAPPED(a) ? 1 : 0;

    for (i = 0; i < ndim; i++) {
        if (i == axis) {
            it->astride = astrides[i];
            it->ystride = ystrides[i];
            it->zstride = zstrides[i];
            it->length = shape[i];
        } else {
            it->indices[j] = 0;
            it->astrides[j] = astrides[i];
            it->ystrides[j] = ystrides[i];
            it->zstrides[j] = zstrides[i];
            it->shape[j] = shape[i];
            it->nits *= shape[i];
            j++;
        }
    }
}

#define NEXT3 \
    for (it.i = it.ndim_m2; it.i > -1; it.i--) { \
        if (it.indices[it.i] < it.shape[it.i] - 1) { \
            it.pa += it.astrides[it.i]; \
            it.py += it.ystrides[it.i]; \
            it.pz += it.zstrides[it.i]; \
            it.indices[it.i]++; \
            break; \
        } \
        it.pa -= it.indices[it.i] * it.astrides[it.i]; \
        it.py -= it.indices[it.i] * it.ystrides[it.i]; \
        it.pz -= it.indices[it.i] * it.zstrides[it.i]; \
        it.indices[it.i] = 0; \
    } \
    it.its++;

/* macros used with iterators -------------------------------------------- */

/* most of these macros assume iterator is named `it` */

#define  NDIM           it.ndim_m2 + 2
#define  SHAPE          it.shape
#define  SIZE           it.nits * it.length
#define  LENGTH         it.length
#define  INDEX          it.i

#define  WHILE          while (it.its < it.nits)
#define  WHILE0         it.i = 0; while (it.i < min_count - 1)
#define  WHILE1         while (it.i < window)
#define  WHILE2         while (it.i < it.length)

#define  FOR            for (it.i = 0; it.i < it.length; it.i++)
#define  FOR_REVERSE    for (it.i = it.length - 1; it.i > -1; it.i--)

#define  RESET          it.its = 0;

#define  PA(dtype)      (npy_##dtype *)(it.pa)

/* Input element accessors.  These decode the element according to the
 * iterator's byte-order flag; use BN_SET to write back through an input
 * iterator (e.g. in-place replace/push/partition on a byte-swapped array).
 * Move outputs are written with BN_YI (swap-aware, advances it.i); the
 * remaining raw output macros (YX/YPP) target freshly allocated
 * native-byte-order arrays (rank/argpartition outputs). */
#define  A0(dtype)      BN_GET(dtype, it.pa)
#define  AI(dtype)      BN_GET(dtype, it.pa + it.i * it.astride)
#define  AX(dtype, x)   BN_GET(dtype, it.pa + (x) * it.astride)
#define  AOLD(dtype)    BN_GET(dtype, it.pa + (it.i - window) * it.astride)

#define  SI(pa)         pa[it.i * it.stride]

#define  YPP            *py++
#define  YI(dtype)      *(npy_##dtype *)(it.py + it.i++ * it.ystride)
#define  YX(dtype, x)   *(npy_##dtype *)(it.py + (x) * it.ystride)

#define  ZX(dtype, x)   *(npy_##dtype *)(it.pz + (x) * it.zstride)

#define FILL_Y(value) \
    npy_intp _i; \
    npy_intp size = PyArray_SIZE((PyArrayObject *)y); \
    for (_i = 0; _i < size; _i++) { \
        YPP = value; \
    }

#endif  // ITERATORS_H_
