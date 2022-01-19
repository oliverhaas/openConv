#ctypedef struct COOMatrix:
#    int* rows
#    int* cols
#    double* vals 
#    int nnz
#    int nMemory

#cdef COOMatrix* COOMatrixConstructor(int nMemory = ?) nogil
#cdef int add_COOMatrix(COOMatrix* me, int row, int col, double val) nogil
#cdef int clear_COOMatrix(COOMatrix* me) nogil
#cdef int free_COOMatrix(COOMatrix* me) nogil
