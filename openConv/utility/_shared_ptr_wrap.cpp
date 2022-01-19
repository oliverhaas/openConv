

template <typename T>
struct Ptr_deleter{
    size_t nn;
    void (*free_ptr)(T*, size_t);
    Ptr_deleter(size_t nIn, void (*free_ptrIn)(T*, size_t)){
        this->nn = nIn;
        this->free_ptr = free_ptrIn;
    };
    void operator()(T* ptr){
        free_ptr(ptr, nn);
    };
};
template <typename T>
std::shared_ptr<T> ptr_to_sp (T* ptr, size_t nn, void (*free_ptr)(T*, size_t)) {
    Ptr_deleter dltr(nn,  free_ptr);
    std::shared_ptr<T> sp (ptr, dltr);
    return sp;
};

