from typing import Mapping

from .ast_nodes import ArrayType as ArrayType
from .ast_nodes import FunctionDecl as FunctionDecl
from .ast_nodes import FunctionParameterDecl as FunctionParameterDecl
from .ast_nodes import PointerType as PointerType
from .ast_nodes import ValueType as ValueType

FUNCTIONS: Mapping[str, FunctionDecl]
