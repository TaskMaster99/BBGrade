#pragma once

#include <cmath>
#include <cstddef>
#include <print>
#include <string_view>
#include <cstdint>
#include <memory>


namespace BBGrade
{
template<typename T>
struct NodeData
{
    public:
    std::uint32_t                                                           node_id;
    T                                                                       data     = T{0};
    T                                                                       gradient = T{0};
    std::string                                                             op       = "";
    std::array<std::shared_ptr<NodeData<T>>, 2>                             children;
    std::size_t                                                             children_count = 0;
    constexpr NodeData(std::uint32_t id)                                    noexcept : node_id(id) {};
    explicit constexpr NodeData(std::uint32_t id, const T& d)               noexcept : node_id(id), data(d) {};
    constexpr NodeData(std::uint32_t id, const T& d, std::string_view ope)  noexcept : node_id(id), data(d), op(ope){};
};

template<typename T>
struct NodeValue
{
    public:
    inline static std::uint32_t                   global_node_id = 0UL;
    std::shared_ptr<NodeData<T>>                  ptr;

    NodeValue()                                 : ptr(std::make_shared<NodeData<T>>(global_node_id++)){};
    explicit NodeValue(const T& d)              : ptr(std::make_shared<NodeData<T>>(global_node_id++, d)){};
    NodeValue(const T& d, std::string_view ope) : ptr(std::make_shared<NodeData<T>>(global_node_id++, d, ope)) {};

    constexpr NodeValue(const NodeValue<T>& v) = default;
    constexpr NodeValue<T>&            operator=(const NodeValue<T>& vnode) = default;

    explicit NodeValue(std::shared_ptr<NodeData<T>> p) : ptr(p){};

    constexpr std::uint32_t                 node_id() const {return ptr->node_id;};

    T&                                            data() {return ptr->data;};
    constexpr const T&                            data() const {return ptr->data;};

    T&                                            gradient(){return ptr->gradient;};
    constexpr const T&                            gradient() const{return ptr->gradient;};

    constexpr const std::string&                    op() const{return ptr->op;};
    std::string&                                   op(){return ptr->op;};

    std::array<std::shared_ptr<NodeData<T>>, 2>&                   children(){return ptr->children;};

    constexpr std::size_t                                    children_count() const {return ptr->children_count;};
    std::size_t&                                             children_count(){return ptr->children_count;};



    std::shared_ptr<NodeData<T>>&       operator()(std::size_t i) {return ptr->children[i];};
    const std::shared_ptr<NodeData<T>> operator()(std::size_t i) const {return ptr->children[i];};

    friend NodeValue<T>  operator+(const  NodeValue<T>& u, const  NodeValue<T>& v)
    {
        NodeValue<T> res               = {u.data() + v.data(), "+"};
        res(0)                         = u.ptr;
        res(1)                         = v.ptr;
        res.ptr->children_count        = 2; 
        return res;
    }

    friend NodeValue<T>  operator*(const NodeValue<T>& u, const  NodeValue<T>& v)
    {
        NodeValue<T> res              = {u.data() * v.data(), "*"};
        res(0)                        = u.ptr;
        res(1)                        = v.ptr;
        res.ptr->children_count       = 2; 
        return res;
    }
};

constexpr auto tanh = []<typename  T>(const NodeValue<T>& v) -> NodeValue<T>
{
    NodeValue<T> res                = {std::tanh(v.data()), "tanh"};
    res(0)                          = v.ptr;
    res.ptr->children_count         = 1;
    return res;
};

template<typename T>
void chainRule(std::shared_ptr<NodeData<T>> vnode, const std::string_view op, std::shared_ptr<NodeData<T>> wnode, const T fatherGradient, const T h = T{0.0001})
{
    if(vnode != nullptr)
    {
        if(wnode != nullptr && op == "+")      vnode->gradient += fatherGradient;
        else if(wnode != nullptr && op == "*") vnode->gradient += wnode->data * fatherGradient;
        else if(op == "tanh")                  vnode->gradient += fatherGradient / std::pow(std::cosh(vnode->data), 2);

        if(vnode->children_count > 1)
        {
            chainRule<T>(vnode->children[0], vnode->op, vnode->children[1] , vnode->gradient, h);
            chainRule<T>(vnode->children[1], vnode->op, vnode->children[0] , vnode->gradient, h);
        }
        else if(vnode->children_count == 1)
            chainRule<T>(vnode->children[0], vnode->op, nullptr , vnode->gradient, h);
    }
}
    
template<typename T>
void backpropagation(NodeValue<T>& root, const T h = T{0.0001})
{
    root.gradient() = T{1.0};

    if(root.children_count() > 1)
    {
        chainRule<T>(root(0), root.op(), root(1) , root.gradient(), h);
        chainRule<T>(root(1), root.op(), root(0) , root.gradient(), h);
    }
    else if(root.children_count() == 1)
        chainRule<T>(root(0), root.op(), nullptr , root.gradient(), h);
}


template<typename T>
void searchWritting(const std::shared_ptr<NodeData<T>>& root, std::FILE* file)
{
    std::println(file, ",\"id_{}\"       : {{",                 root->node_id);
    std::println(file, "              \"op\"       : \"{}\",", root->op);
    std::println(file, "              \"data\"     : \"{:.4f}\",", root->data);
    std::println(file, "              \"gradient\" : \"{:.4f}\",", root->gradient);
    std::print(file, "              \"children\"   : [");


    for(std::size_t i = 0; i < root->children_count; ++i)
    {
        if(i == 0)
            std::print(file, "\"id_{}\"",  root->children[i]->node_id);
        else
            std::print(file, ",\"id_{}\"", root->children[i]->node_id);
    }

    std::println(file, "]");
    std::println(file, "}}");

    //std::println("root child count : {}", root.children_count());
    for(std::size_t i = 0; i < root->children_count; ++i)
    {
        searchWritting(root->children[i], file);
    }
}

template<typename T>
void toJson(const NodeValue<T>& root)
{
    std::FILE* file = std::fopen("graph/nn.json", "w");
    std::println(file, "{{");
    {
        std::println(file, "\"id_{}\"       : {{",                 root.node_id());
        std::println(file, "              \"op\"       : \"{}\",", root.op());
        std::println(file, "              \"data\"     : \"{:.4f}\",", root.data());
        std::println(file, "              \"gradient\" : \"{:.4f}\",", root.gradient());
        std::print(file, "              \"children\"   : [");

        for(std::size_t i = 0; i <root.children_count(); ++i)
        {
            if(root(i) != nullptr)
            {
                if(i == 0)
                    std::print(file, "\"id_{}\"",root(i)->node_id);
                else
                    std::print(file, ",\"id_{}\"",root(i)->node_id);
            }
        }
        std::println(file, "]");

        std::println(file, "}}");
    }

    if(root.children_count() != 0)
    {
        std::println("root child count : {}", root.children_count());
        for(std::size_t i = 0; i < root.children_count(); ++i)
            searchWritting(root(i), file);
    }
    std::println(file, "}}");
    std::fclose(file);
}
}