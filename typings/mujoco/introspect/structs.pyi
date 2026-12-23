from typing import Mapping

from .ast_nodes import AnonymousStructDecl as AnonymousStructDecl
from .ast_nodes import AnonymousUnionDecl as AnonymousUnionDecl
from .ast_nodes import ArrayType as ArrayType
from .ast_nodes import PointerType as PointerType
from .ast_nodes import StructDecl as StructDecl
from .ast_nodes import StructFieldDecl as StructFieldDecl
from .ast_nodes import ValueType as ValueType

STRUCTS: Mapping[str, StructDecl]
