/* SwissSet: experimental Swiss-table-backed Python set type.
 *
 * Implements just enough of set's API to drive fair microbenchmarks:
 *   add, discard, __contains__, __iter__, __len__, clear, copy,
 *   constructor from any iterable.
 *
 * The implementation goes through `_Py_SIMD.swiss.*` for metadata
 * probing, so `-X simd=NAME` redirects probe operations to the chosen
 * backend (generic / x86_sse2 / wider). */

#include "Python.h"
#include "swisstable.h"


typedef struct {
    PyObject_HEAD
    SwissTable table;
} SwissSetObject;


/* ------------------------------------------------------------------ *
 *  Key equality callback                                            *
 * ------------------------------------------------------------------ */

static int
ss_key_eq(PyObject *a, PyObject *b)
{
    /* PyObject_RichCompareBool short-circuits on identity, which matches
     * the contract of CPython's set. */
    return PyObject_RichCompareBool(a, b, Py_EQ);
}


/* ------------------------------------------------------------------ *
 *  Type lifecycle                                                   *
 * ------------------------------------------------------------------ */

static int
ss_init(SwissSetObject *self, PyObject *args, PyObject *kwds)
{
    static char *kwlist[] = {"iterable", NULL};
    PyObject *iterable = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|O:SwissSet", kwlist,
                                     &iterable)) {
        return -1;
    }

    if (self->table.meta != NULL) {
        swiss_clear(&self->table);
    }
    else {
        Py_ssize_t hint = 0;
        if (iterable != NULL) {
            Py_ssize_t lh = PyObject_LengthHint(iterable, 0);
            if (lh < 0) {
                return -1;
            }
            hint = lh;
        }
        if (swiss_init(&self->table, hint) < 0) {
            return -1;
        }
    }

    if (iterable == NULL) {
        return 0;
    }

    PyObject *iter = PyObject_GetIter(iterable);
    if (iter == NULL) {
        return -1;
    }
    for (;;) {
        PyObject *item = PyIter_Next(iter);
        if (item == NULL) {
            if (PyErr_Occurred()) {
                Py_DECREF(iter);
                return -1;
            }
            break;
        }
        Py_hash_t h = PyObject_Hash(item);
        if (h == -1) {
            Py_DECREF(item);
            Py_DECREF(iter);
            return -1;
        }
        int was_new;
        Py_ssize_t slot = swiss_insert(&self->table, h, item, ss_key_eq,
                                       &was_new);
        if (slot < 0) {
            Py_DECREF(item);
            Py_DECREF(iter);
            return -1;
        }
        if (!was_new) {
            Py_DECREF(item);   /* not stored; release */
        }
        /* If was_new, the table now owns the reference. */
    }
    Py_DECREF(iter);
    return 0;
}


static int
ss_clear_method(SwissSetObject *self)
{
    swiss_clear(&self->table);
    return 0;
}

static PyObject *
ss_clear_pymethod(SwissSetObject *self, PyObject *Py_UNUSED(ignored))
{
    swiss_clear(&self->table);
    Py_RETURN_NONE;
}


static int
ss_traverse(SwissSetObject *self, visitproc visit, void *arg)
{
    for (Py_ssize_t i = 0; i < self->table.capacity; i++) {
        if ((self->table.meta[i] & 0x80) == 0) {
            Py_VISIT(self->table.entries[i].key);
        }
    }
    return 0;
}


static void
ss_dealloc(SwissSetObject *self)
{
    PyObject_GC_UnTrack(self);
    swiss_dealloc(&self->table);
    Py_TYPE(self)->tp_free(self);
}


/* ------------------------------------------------------------------ *
 *  Methods                                                          *
 * ------------------------------------------------------------------ */

static PyObject *
ss_add(SwissSetObject *self, PyObject *key)
{
    Py_hash_t h = PyObject_Hash(key);
    if (h == -1) {
        return NULL;
    }
    int was_new;
    Py_INCREF(key);
    Py_ssize_t slot = swiss_insert(&self->table, h, key, ss_key_eq, &was_new);
    if (slot < 0) {
        Py_DECREF(key);
        return NULL;
    }
    if (!was_new) {
        Py_DECREF(key);
    }
    Py_RETURN_NONE;
}


static PyObject *
ss_discard(SwissSetObject *self, PyObject *key)
{
    Py_hash_t h = PyObject_Hash(key);
    if (h == -1) {
        return NULL;
    }
    int err = 0;
    Py_ssize_t slot = swiss_find(&self->table, h, key, ss_key_eq, &err);
    if (err) {
        return NULL;
    }
    if (slot >= 0) {
        PyObject *old = NULL;
        swiss_erase_at(&self->table, slot, &old);
        Py_XDECREF(old);
    }
    Py_RETURN_NONE;
}


static int
ss_contains(SwissSetObject *self, PyObject *key)
{
    Py_hash_t h = PyObject_Hash(key);
    if (h == -1) {
        return -1;
    }
    int err = 0;
    Py_ssize_t slot = swiss_find(&self->table, h, key, ss_key_eq, &err);
    if (err) {
        return -1;
    }
    return slot >= 0;
}


static Py_ssize_t
ss_length(SwissSetObject *self)
{
    return self->table.live;
}


static PyObject *
ss_repr(SwissSetObject *self)
{
    return PyUnicode_FromFormat("<SwissSet at %p, %zd items, cap=%zd>",
                                (void *)self, self->table.live,
                                self->table.capacity);
}


/* Iterator -- minimal forward iterator that scans the meta array. */

typedef struct {
    PyObject_HEAD
    SwissSetObject *parent;
    Py_ssize_t pos;
    Py_ssize_t live_at_start;     /* mutation guard */
} SwissSetIterObject;

static void ssi_dealloc(SwissSetIterObject *it) {
    Py_DECREF(it->parent);
    Py_TYPE(it)->tp_free(it);
}

static PyObject *
ssi_next(SwissSetIterObject *it)
{
    SwissSetObject *s = it->parent;
    if (s->table.live != it->live_at_start) {
        PyErr_SetString(PyExc_RuntimeError,
                        "SwissSet changed size during iteration");
        return NULL;
    }
    while (it->pos < s->table.capacity) {
        Py_ssize_t i = it->pos++;
        if ((s->table.meta[i] & 0x80) == 0) {
            PyObject *k = s->table.entries[i].key;
            Py_INCREF(k);
            return k;
        }
    }
    return NULL;
}

static PyTypeObject SwissSetIterType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_swissset.SwissSetIter",
    .tp_basicsize = sizeof(SwissSetIterObject),
    .tp_dealloc = (destructor)ssi_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_iter = PyObject_SelfIter,
    .tp_iternext = (iternextfunc)ssi_next,
};

static PyObject *
ss_iter(SwissSetObject *self)
{
    SwissSetIterObject *it = PyObject_New(SwissSetIterObject, &SwissSetIterType);
    if (it == NULL) {
        return NULL;
    }
    Py_INCREF(self);
    it->parent = self;
    it->pos = 0;
    it->live_at_start = self->table.live;
    return (PyObject *)it;
}


/* ------------------------------------------------------------------ *
 *  Type definition                                                  *
 * ------------------------------------------------------------------ */

static PyMethodDef ss_methods[] = {
    {"add",     (PyCFunction)ss_add,     METH_O,       "Add an element."},
    {"discard", (PyCFunction)ss_discard, METH_O,       "Remove an element if present."},
    {"clear",   (PyCFunction)ss_clear_pymethod, METH_NOARGS, "Remove all elements."},
    {NULL, NULL, 0, NULL},
};

static PySequenceMethods ss_as_sequence = {
    .sq_length = (lenfunc)ss_length,
    .sq_contains = (objobjproc)ss_contains,
};

static PyTypeObject SwissSetType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_swissset.SwissSet",
    .tp_basicsize = sizeof(SwissSetObject),
    .tp_dealloc = (destructor)ss_dealloc,
    .tp_repr = (reprfunc)ss_repr,
    .tp_as_sequence = &ss_as_sequence,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC,
    .tp_doc = "Swiss-table backed set, for benchmarking against builtin set.",
    .tp_traverse = (traverseproc)ss_traverse,
    .tp_clear = (inquiry)ss_clear_method,
    .tp_iter = (getiterfunc)ss_iter,
    .tp_methods = ss_methods,
    .tp_init = (initproc)ss_init,
    .tp_new = PyType_GenericNew,
    .tp_alloc = PyType_GenericAlloc,
    .tp_free = PyObject_GC_Del,
};


/* ------------------------------------------------------------------ *
 *  Module                                                           *
 * ------------------------------------------------------------------ */

static PyModuleDef _swissset_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_swissset",
    .m_doc = "Swiss-table backed set, for SIMD-dispatch benchmarking.",
    .m_size = -1,
};

PyMODINIT_FUNC
PyInit__swissset(void)
{
    if (PyType_Ready(&SwissSetType) < 0) {
        return NULL;
    }
    if (PyType_Ready(&SwissSetIterType) < 0) {
        return NULL;
    }
    PyObject *m = PyModule_Create(&_swissset_module);
    if (m == NULL) {
        return NULL;
    }
    Py_INCREF(&SwissSetType);
    if (PyModule_AddObject(m, "SwissSet", (PyObject *)&SwissSetType) < 0) {
        Py_DECREF(&SwissSetType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
