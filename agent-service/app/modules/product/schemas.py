from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class ProductResponse(BaseModel):
    """保险产品响应结果"""
    # 允许从 ORM 对象(如 Product)读取属性来填充，便于 service 直接传 ORM 对象
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    clause_name: str
    category: str
    insurer: str
    image_url: str | None = None
    description: str | None = None
    min_premium: Decimal | None = None
    max_premium: Decimal | None = None
    target_group: str | None = None
    highlights: list[str] | None = None
    status: str


class ProductPageResponse(BaseModel):
    """产品列表分页信封：frontend 的 ProductPage 期望此结构"""
    items: list[ProductResponse]
    total: int
    page: int
    page_size: int
