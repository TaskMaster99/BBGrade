#pragma once

#include <cmath>
#include <memory>
#include <string_view>
#include "dag.hpp"

namespace BBGrade
{


template<typename T>
void chainRule(std::shared_ptr<NodeInfo<T>> father,std::shared_ptr<NodeInfo<T>> child1, std::shared_ptr<NodeInfo<T>> child2, const OP op)
{
    if(child1 != nullptr)
    {
        if(child2 != nullptr)
        {
            switch (op) 
            {
                case OP::SUM : 
                child1->gradient += father->gradient;
                child2->gradient += father->gradient;
                break;

                case OP::SUB : 
                child1->gradient += father->gradient;
                child2->gradient -= father->gradient;
                break;

                case OP::MUL : 
                child1->gradient += child2->data * father->gradient;
                child2->gradient += child1->data * father->gradient;
                break;

                case OP::DIV :
                child1->gradient += father->gradient/child2->data;
                child2->gradient -= (child1->data/(child2->data * child2->data)) * father->gradient;
                break;

                default:
                break;
            }
            
            if(child2->children_count > 1)
            {
                chainRule<T>(child2 ,child2->children[0], child2->children[1], child2->op);
            }
            else if(child2->children_count == 1)
                chainRule<T>(child2 ,child2->children[0], nullptr, child2->op);
        }
        else
        {
            switch(op)
            {
                case OP::ID : 
                child1->gradient += father->gradient;
                break;

                case OP::SIG : 
                child1->gradient += father->data*(T{1.0} - father->data)*father->gradient;
                break;

                case OP::TANH : 
                child1->gradient += (T{1.0} - father->data*father->data)*father->gradient;   
                break;

                case OP::RELU : 
                child1->gradient += (child1->data > T{0.0} ? T{1.0} : T{0.0})*father->gradient;
                break;

                case OP::LRELU : 
                child1->gradient += (child1->data > T{0.0} ? T{1.0} : T{0.001})*father->gradient;
                break;

                case OP::SILU :
                {
                    auto d = (T{1.0} + std::exp(-child1->data));
                    d *= d;
                    child1->gradient += ((T{1.0} + std::exp(-child1->data)*(T{1.0} + child1->data))/d)*father->gradient;
                }
                break;

                default:
                break;
            }
        }

            if(child1->children_count > 1)
            {
                chainRule<T>(child1 ,child1->children[0], child1->children[1], child1->op);
            }
            else if(child1->children_count == 1)
                chainRule<T>(child1 ,child1->children[0], nullptr, child1->op);

    }
}
    
template<typename T>
void backPropagation(Node<T>& root)
{
    root.gradient() = T{1.0};

    if(root.children_count() > 1)
    {
        chainRule<T>(root.ptr ,root(0), root(1), root.ptr->op);
    }
    else if(root.children_count() == 1)
        chainRule<T>(root.ptr ,root(0), nullptr, root.ptr->op);
}

}