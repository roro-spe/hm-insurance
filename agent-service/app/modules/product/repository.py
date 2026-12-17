from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from decimal import Decimal
from app.modules.product.models import Product


class ProductRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def find_by_category(
        self,
        category: str | None = None,
    ) -> list[Product]:
        # 1.组装查询条件
        # 1.1.默认只查询active状态的产品
        conditions = [Product.status == "active"]
        # 1.2.如果有category，则添加category过滤
        if category:
            conditions.append(Product.category == category)

        # 2.查询产品列表
        products = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(Product.id.asc())
        )
        return products.all()

    # 分页查询：返回当前页产品 + 符合条件的总数
    async def find_page(
        self,
        category: str | None = None,
        page: int = 1,
        page_size: int = 6,
    ) -> tuple[list[Product], int]:
        # 1.组装查询条件（只查active，可选按category过滤）
        conditions = [Product.status == "active"]
        if category:
            conditions.append(Product.category == category)

        # 2.统计总数（分页器的 total 依赖它）
        total = await self.session.scalar(
            select(func.count())
            .select_from(Product)
            .where(*conditions)
        )

        # 3.查询当前页：OFFSET 跳过 (page-1)*page_size 行，LIMIT 取 page_size 条
        page_products = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(Product.id.asc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(page_products.all()), total or 0

    # 查询推荐候选产品
    async def find_limited_by_category(
            self,
            category: str,
            premium_min: Decimal | None,
            limit: int = 5,
    )->list[Product]:
        conditions=[
            Product.status == "active",
            Product.category == category,
        ]
        if premium_min is not None:
            conditions.append(Product.min_premium < premium_min)
        products= await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(
                Product.min_premium.asc().nullslast(),
                Product.id.asc(),
            )
            .limit(limit)
        )
        return products.all()

    # 按名称/条款文件名模糊查询产品（用于「用户报产品名，需要拿到 product_id」的场景）
    async def find_by_name_keyword(
            self,
            keyword: str,
            limit: int = 10,
    ) -> list[Product]:
        # 1.转义 LIKE 通配符，避免用户传入的 % _ 被当成通配符
        escaped = (
            keyword.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        pattern = f"%{escaped}%"
        # 2.产品名或条款文件名命中都算（用户可能报的是条款全称）
        products = await self.session.scalars(
            select(Product)
            .where(
                Product.status == "active",
                or_(
                    Product.name.ilike(pattern, escape="\\"),
                    Product.clause_name.ilike(pattern, escape="\\"),
                ),
            )
            .order_by(Product.id.asc())
            .limit(limit)
        )
        return list(products.all())