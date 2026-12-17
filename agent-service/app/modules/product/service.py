from sqlalchemy.ext.asyncio.session import AsyncSession
from decimal import Decimal
from app.modules.product.repository import ProductRepository
from app.modules.product.models import Product
from app.modules.product.schemas import ProductPageResponse


class ProductService:
    def __init__(self,session:AsyncSession):
        self.session = session
        self.repository = ProductRepository(session)

    async def list_products(
            self,
            category: str | None = None,
            page: int = 1,
            page_size: int = 6,
    ) -> ProductPageResponse:
        items, total = await self.repository.find_page(category, page, page_size)
        # 组装成 frontend 的 ProductPage 期望的分页信封
        return ProductPageResponse(items=items, total=total, page=page, page_size=page_size)

    # 查询推荐候选产品
    async def list_candidates(
            self,
            categories: list[str],
            premium_min: Decimal | None,
            limit_per_category: int,
    ) -> list[Product]:
        candidate_products: list[Product] = []
        # 使用集合去重dict.fromkeys()
        for category in dict.fromkeys(categories):
            products = await self.repository.find_limited_by_category(
                category=category,
                premium_min=premium_min,
                limit=limit_per_category,
            )
            candidate_products.extend(products)

        return candidate_products

    # 按名称/条款名关键词搜索产品
    async def search_products_by_name(
            self,
            keyword: str,
            limit: int = 10,
    ) -> list[Product]:
        return await self.repository.find_by_name_keyword(keyword, limit)
