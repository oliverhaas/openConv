

#from .helper cimport *
#from .helper import *


#####################################################################################################################################
#cdef COOMatrix* COOMatrixConstructor(int nMemory = 100) nogil:
#    
#    cdef:
#        COOMatrix* me
#    
#    me = <COOMatrix*> malloc(sizeof(COOMatrix))
#    allocate_COOMatrix(me, nMemory)
#    me.nnz = 0

#    return me
#    

#cdef int allocate_COOMatrix(COOMatrix* me, int nMemory) nogil:

#    me.rows = <int*> malloc(nMemory*sizeof(int))
#    me.cols = <int*> malloc(nMemory*sizeof(int))
#    me.vals = <double*> malloc(nMemory*sizeof(double))
#    me.nMemory = nMemory
#    
#    return co.success


#cdef int extendMemory_COOMatrix(COOMatrix* me, int nMemory) nogil:
#    
#    cdef:
#        int* rowsOld = me.rows
#        int* colsOld = me.cols
#        double* valsOld = me.vals
#        int nnzOld = me.nnz
#        int ii
#    
#    allocate_COOMatrix(me, nMemory)
#    for ii in range(nnzOld):
#        me.rows[ii] = rowsOld[ii]
#        me.cols[ii] = colsOld[ii]
#        me.vals[ii] = valsOld[ii]
#    me.nnz = nnzOld
#        
#    free(rowsOld)
#    free(colsOld)
#    free(valsOld)
#    
#    return co.success
#    
#    
#cdef int add_COOMatrix(COOMatrix* me, int row, int col, double val) nogil:

#    if me.nMemory <= me.nnz:
#        extendMemory_COOMatrix(me, <int> (me.nMemory*1.1 + 100))
#    
#    me.rows[me.nnz] = row
#    me.cols[me.nnz] = col
#    me.vals[me.nnz] = val
#    me.nnz += 1
#    
#    return co.success


#cdef int clear_COOMatrix(COOMatrix* me) nogil:

#    me.nnz = 0
#    
#    return co.success


#cdef int free_COOMatrix(COOMatrix* me) nogil:

#    free(me.rows)
#    free(me.cols)
#    free(me.vals)
#    
#    return co.success







