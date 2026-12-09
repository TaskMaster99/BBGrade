#pragma once

#include "activation.hpp"
#include "train.hpp"
#include <print>


namespace BBGrade 
{

template<typename T>
void searchWritting(const std::shared_ptr<NodeInfo<T>>& root, std::FILE* file)
{
    std::println(file, ",\"id_{}\"       : {{",                 root->node_id);
    std::println(file, "              \"op\"       : \"{}\",", root->get_string_op());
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

    for(std::size_t i = 0; i < root->children_count; ++i)
    {
        searchWritting(root->children[i], file);
    }
}

template<typename T>
void toJson(const Node<T>& root)
{
    std::FILE* file = std::fopen("graph/nn.json", "w");
    std::println(file, "{{");
    {
        std::println(file, "\"id_{}\"       : {{",                 root.node_id());
        std::println(file, "              \"op\"       : \"{}\",", root.ptr->get_string_op());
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
        for(std::size_t i = 0; i < root.children_count(); ++i)
            searchWritting(root(i), file);
    }
    std::println(file, "}}");
    std::fclose(file);
}


}