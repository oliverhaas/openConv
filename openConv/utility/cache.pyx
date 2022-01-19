

# This has to be here and can't be indirectly cimported, see https://github.com/cython/cython/issues/3781.
from cython.operator cimport dereference as deref   


########################################################################################################################
cdef class Cache:


    def __init__(Cache self, size_t maxSize, size_t maxMemSize):
        self.maxSize = maxSize
        self.maxMemSize = maxMemSize
        self.currentMemSize = 0


####################################################

cdef class PyCache(Cache):


    cdef void add(PyCache self, object key, object val):
        self.shrink()
        # If key/val already exists in hmap this overwrites old entry. With Python refcounting this isn't a problem.
        self.hmap[key] = val
        self.que.append(key)
        self.currentMemSize += self.memSize(key, val)


    cdef void shrink(PyCache self):

        cdef int nToDel, memToDel
        
        if len(self.que) >= self.maxSize or self.currentMemSize > self.maxMemSize:
            nToDel = (<int> len(self.que)) - self.maxSize + 1
            memToDel = (<int> self.currentMemSize) - self.maxMemSize
            for key in self.que[:]:
                if nToDel <= 0 and memToDel <= 0:
                    break
                nToDel -= 1
                val = self.hmap[key]
                memToDel -= self.memSize(key, val)
                self.currentMemSize -= self.memSize(key, val)
                del self.hmap[key]
                self.que.remove(key)
        return


    cdef object calc(PyCache self, object key):
        critical('utility.cache.PyCache.calc', 'Need to implement this for specific use case.')


    cdef size_t memSize(PyCache self, object key, object val):
        # NOTE: This is recommended to be implemented to be fast, possibly just an estimate.
        critical('utility.cache.PyCache.memSize', 'Need to implement this for specific use case.')


    cdef object get(PyCache self, object key):
        # NOTE: This might not be exactly what one needs, but it's the default behavior.
        try:
            val = self.hmap[key]
        except KeyError:
            val = self.calc(key)
            self.add(key, val)
        return val

####################################################
cdef class SpDblCache(Cache):


    cdef void add(SpDblCache self, long long key, shared_ptr[double] ptr) nogil:
        
        cdef shared_ptr[lock_guard[recursive_mutex]] lck = make_shared[lock_guard[recursive_mutex]](self.mtx)
        
        self.shrink()
        
        # TODO If key/val already exists in hmap this produces problems.
        # get() already checks for that though, so think about it later.
        self.hmap[key] = ptr
        self.que.push_back(key)
        self.currentMemSize += self.memSize(key)


    cdef void shrink(SpDblCache self) nogil:

        cdef shared_ptr[lock_guard[recursive_mutex]] lck = make_shared[lock_guard[recursive_mutex]](self.mtx)
        cdef long long key, nToDel, memToDel
        cdef cpp_list[long long].iterator it
        
        if self.que.size() >= self.maxSize or self.currentMemSize > self.maxMemSize:
            nToDel = (<long long> self.que.size()) - self.maxSize + 1
            memToDel = (<long long> self.currentMemSize) - self.maxMemSize
            it = self.que.begin()
            while not it == self.que.end():
                if nToDel <= 0 and memToDel <= 0:
                    break
                key = deref(it)
                self.hmap.erase(key)
                nToDel -= 1
                memToDel -= self.memSize(key)
                self.currentMemSize -= self.memSize(key)
                it = self.que.erase(it)
        return


    cdef shared_ptr[double] calc(SpDblCache self, long long key) nogil:
        # NOTE: This one does the allocation of the actual ptr to the values as well (could be more complicated init).
        critical('utility.cache.SpDblCache.calc', 'Need to implement this for specific use case.')


    cdef size_t memSize(SpDblCache self, long long key) nogil:
        # NOTE: This should be implemented to be fast, possibly just an upper bound estimate.
        critical('utility.cache.SpDblCache.memSize', 'Need to implement this for specific use case.')


    cdef shared_ptr[double] get(SpDblCache self, long long key) nogil:
        
        cdef shared_ptr[lock_guard[recursive_mutex]] lck = make_shared[lock_guard[recursive_mutex]](self.mtx)
        
        if self.hmap.find(key) == self.hmap.end():
            self.add(key, self.calc(key))
        else:
            self.que.remove(key)
            self.que.push_back(key)
        return self.hmap[key]


####################################################

cdef class IntSpDblCache(Cache):


    cdef void add(IntSpDblCache self, long long key, shared_ptr[intSpDbl] ptr) nogil:
        
        cdef shared_ptr[lock_guard[recursive_mutex]] lck = make_shared[lock_guard[recursive_mutex]](self.mtx)
        
        self.shrink()
        
        # TODO If key/val already exists in hmap this produces problems.
        # get() already checks for that though, so think about it later.
        self.hmap[key] = ptr
        self.que.push_back(key)
        self.currentMemSize += self.memSize(key)


    cdef void shrink(IntSpDblCache self) nogil:

        cdef shared_ptr[lock_guard[recursive_mutex]] lck = make_shared[lock_guard[recursive_mutex]](self.mtx)
        cdef long long key, nToDel, memToDel
        cdef cpp_list[long long].iterator it
        
        if self.que.size() >= self.maxSize or self.currentMemSize > self.maxMemSize:
            nToDel = (<long long> self.que.size()) - self.maxSize + 1
            memToDel = (<long long> self.currentMemSize) - self.maxMemSize
            it = self.que.begin()
            while not it == self.que.end():
                if nToDel <= 0 and memToDel <= 0:
                    break
                key = deref(it)
                self.hmap.erase(key)
                nToDel -= 1
                memToDel -= self.memSize(key)
                self.currentMemSize -= self.memSize(key)
                it = self.que.erase(it)
        return


    cdef shared_ptr[intSpDbl] calc(IntSpDblCache self, long long key) nogil:
        # NOTE: This one does the allocation of the actual ptr to the values as well (could be more complicated init).
        critical('utility.cache.SpDblCache.calc', 'Need to implement this for specific use case.')


    cdef size_t memSize(IntSpDblCache self, long long key) nogil:
        # NOTE: This should be implemented to be fast, possibly just an upper bound estimate.
        critical('utility.cache.SpDblCache.memSize', 'Need to implement this for specific use case.')


    cdef shared_ptr[intSpDbl] get(IntSpDblCache self, long long key) nogil:
        
        cdef shared_ptr[lock_guard[recursive_mutex]] lck = make_shared[lock_guard[recursive_mutex]](self.mtx)
        
        if self.hmap.find(key) == self.hmap.end():
            self.add(key, self.calc(key))
        else:
            self.que.remove(key)
            self.que.push_back(key)
        return self.hmap[key]

####################################################
cdef class SpMpfCache(Cache):


    cdef void add(SpMpfCache self, long long key, shared_ptr[mp.mpf] ptr) nogil:
        
        cdef shared_ptr[lock_guard[recursive_mutex]] lck = make_shared[lock_guard[recursive_mutex]](self.mtx)
        
        self.shrink()
        
        # TODO If key/val already exists in hmap this produces problems.
        # get() already checks for that though, so shouldn't caus problems. Think about it later.
        self.hmap[key] = ptr
        self.que.push_back(key)
        self.currentMemSize += self.memSize(key, mp.get_prec(ptr.get()))     # TODO NULL/nullptr check?


    cdef void shrink(SpMpfCache self) nogil:

        cdef shared_ptr[lock_guard[recursive_mutex]] lck = make_shared[lock_guard[recursive_mutex]](self.mtx)
        cdef long long key, nToDel, memToDel
        cdef cpp_list[long long].iterator it
        cdef size_t mem
        
        if self.que.size() >= self.maxSize or self.currentMemSize > self.maxMemSize:
            nToDel = (<long long> self.que.size()) - self.maxSize + 1
            memToDel = (<long long> self.currentMemSize) - self.maxMemSize
            it = self.que.begin()
            while not it == self.que.end():
                if nToDel <= 0 and memToDel <= 0:
                    break
                key = deref(it)
                mem = self.memSize(key, mp.get_prec(self.hmap[key].get()))   # TODO check, NULL/nullptr check?
                self.hmap.erase(key)
                nToDel -= 1
                memToDel -= mem
                self.currentMemSize -= mem
                it = self.que.erase(it)
        return


    cdef shared_ptr[mp.mpf] calc(SpMpfCache self, long long key, unsigned int prec) nogil:
        # NOTE: This one does the allocation of the actual ptr to the values as well (could be more complicated init).
        critical('utility.cache.SpMpfCache.calc', 'Need to implement this for specific use case.')


    cdef size_t memSize(SpMpfCache self, long long key, unsigned int prec) nogil:
        # NOTE: This should be implemented to be fast, possibly just an upper bound estimate.
        critical('utility.cache.SpMpfCache.memSize', 'Need to implement this for specific use case.')


    cdef shared_ptr[mp.mpf] get(SpMpfCache self, long long key, unsigned int minPrec) nogil:
        
        cdef shared_ptr[lock_guard[recursive_mutex]] lck = make_shared[lock_guard[recursive_mutex]](self.mtx)
        cdef shared_ptr[mp.mpf] ret
        if self.hmap.find(key) == self.hmap.end():
            ret = self.calc(key, minPrec)
            self.add(key, ret)
        else:
            ret = self.hmap[key]
            if mp.get_prec(ret.get()) < minPrec:
                self.que.remove(key)
                self.hmap.erase(key)
                self.que.push_back(key)
                ret = self.calc(key, minPrec)
                self.add(key, ret)
                self.hmap[key] = ret
            else:
                self.que.remove(key)
                self.que.push_back(key)
        return ret


####################################################












