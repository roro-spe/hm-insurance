
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.database import get_session
from app.modules.product.schemas import ProductPageResponse, ProductResponse
from app.modules.product.service import ProductService
from decimal import Decimal

router = APIRouter(prefix="/api/v1/products", tags=["产品相关接口"])

# 依赖注入：获取ProductService
async def get_product_service(session: AsyncSession = Depends(get_session)):
    service=ProductService(session)
    yield service

@router.get("", response_model=ProductPageResponse)
async def list_products(
    category: str | None = None,
    page: int = Query(1, ge=1),          # 页码，从1开始
    page_size: int = Query(6, ge=1, le=100),  # 每页条数
    service: ProductService = Depends(get_product_service),
) -> ProductPageResponse:
    # 2.查询并返回产品列表（分页信封）
    return await service.list_products(category, page, page_size)

@router.get("/candidates", response_model=list[ProductResponse])
async def list_candidates(
        # categories 没有默认值，因此至少要传一个险种
        categories: list[str] = Query(..., min_length=1),
        premium_min: Decimal | None = None,
        limit_per_category: int = 5,
        service: ProductService = Depends(get_product_service),
) -> list[ProductResponse]:
    return await service.list_candidates(
        categories=categories,
        premium_min=premium_min,
        limit_per_category=limit_per_category,
    )
