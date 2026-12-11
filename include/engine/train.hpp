#pragma once

#include <cmath>
#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>
#include "dag.hpp"

namespace BBGrade
{


template<typename T>
void searchReset(const std::shared_ptr<NodeInfo<T>>& root)
{
    root->wasReached = false;

    for(std::size_t i = 0; i < root->children_count; ++i)
    {
        searchReset(root->children[i]);
    }
}


template<typename T>
void reset(const std::vector<Node<T>>& nn_root)
{
    for(auto& root : nn_root)
    {
        root.ptr->wasReached = false;   
        if(root.children_count() != 0)
        {
            for(std::size_t i = 0; i < root.children_count(); ++i)
                searchReset(root(i));
        }
    }
}

template<typename T>
void backTopoSort(const std::shared_ptr<NodeInfo<T>> root, std::vector<std::shared_ptr<NodeInfo<T>>>& list)
{

    if(root == nullptr || root->wasReached) return;

    for(std::size_t i = 0; i < root->children_count; ++i)
    {
        backTopoSort(root->children[i], list);   
    }

    list.push_back(root);
    root->wasReached = true;
}

template<typename T>
void topoSortM( std::vector<Node<T>>& nn_root, std::vector<std::shared_ptr<NodeInfo<T>>>& list)
{
    list.clear();

    for(auto& root : nn_root)
        backTopoSort(root.ptr, list);

    for(auto& node : list)
        node->wasReached = false;
}

template<typename T>
void topoSortS( Node<T>& root, std::vector<std::shared_ptr<NodeInfo<T>>>& list)
{
    list.clear();
    backTopoSort(root.ptr, list);

    for(auto& node : list)
        node->wasReached = false;
}
    
template<typename T>
void backPropagation(Node<T>& root)
{
    root.gradient() = T{1.0};

    std::vector<std::shared_ptr<NodeInfo<T>>> sorted_node;

    topoSortS(root, sorted_node);

    auto right = sorted_node.rbegin();
    auto left = sorted_node.rend();

    for(auto node = right; node != left; node ++)
        (*(*(node))).backWard();
}

template<typename T>
void backPropagation(std::vector<Node<T>>& roots)
{
    for(auto& root : roots)
        root.gradient() = T{1.0};

    std::vector<std::shared_ptr<NodeInfo<T>>> sorted_node;

    topoSortM(roots, sorted_node);

    auto right = sorted_node.rbegin();
    auto left = sorted_node.rend();

    for(auto node = right; node != left; node ++)
        (*(*(node))).backWard();
}

}